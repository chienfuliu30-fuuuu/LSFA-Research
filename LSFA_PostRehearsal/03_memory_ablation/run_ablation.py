"""Audit, smoke-test, benchmark and train the Step 4 controlled adapters."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from controlled_model import (HERE, R2C, WORKSPACE, DiskQueue, ListQueue, build_model,
                              load_config, write_configuration)


def now():
    return datetime.now().astimezone().isoformat()


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def proc_io():
    return {key.rstrip(":"): int(value) for key, value in
            (line.split() for line in Path("/proc/self/io").read_text().splitlines())}


def io_delta(before, after):
    return {key: after[key] - before[key] for key in ("read_bytes", "write_bytes")}


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def gpu_settings():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)


def queue_smoke():
    with tempfile.TemporaryDirectory() as tmp:
        for dtype in (torch.float16, torch.float32):
            fifo = ListQueue(9)
            disk = DiskQueue(Path(tmp) / f"queue-{dtype}.dat", 9, 2)
            expected = torch.empty(0, 2)
            for size in (0, 7, 3, 6, 9, 12, 2):
                rows = torch.arange(size * 2, dtype=dtype).reshape(size, 2) + 20 * len(expected)
                expected = torch.cat((expected, rows.float()))[-9:]
                fifo.extend(rows)
                disk.extend(rows)
                assert len(fifo) == len(disk) == len(expected)
                a, b = list(fifo.chunks(4)), list(disk.chunks(4))
                assert len(a) == len(b)
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                if a:
                    torch.testing.assert_close(torch.cat(a), expected, rtol=0, atol=0)
            disk.flush()
    print("FIFO contents, capacities, dtype and chunk order match across wrap/overflow.")


def profile(common, smoke):
    return dict(common, local_capacity=193 if smoke else 6400, global_capacity=8 if smoke else 100,
                activation_margin=0, ifc_warmup=1, accum_iter=1, clc_tile=64 if smoke else common["clc_tile"],
                ifc_chunk=64 if smoke else common["ifc_chunk"], tokens=144 if smoke else 1152,
                warmups=0 if smoke else 1, measured_iterations=1 if smoke else 3)


def input_batch(cfg):
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 51)
    n, tokens = cfg["batch_size"], cfg["tokens"]
    def activation(*shape):
        return torch.randn(*shape, device="cuda", generator=rng) * 0.03
    xyz = activation(n, tokens, 1152)
    xyz[:, :tokens // 32] = 0
    return (xyz, None, None, activation(n, tokens + 1, 768), None, None,
            activation(n, tokens, 768), None, 0, torch.zeros(n, dtype=torch.long))


def fill_banks(model, cfg):
    rng = torch.Generator().manual_seed(cfg["seed"] + 13)
    for banks, rows, dim in zip(model.banks(),
                               [cfg["local_capacity"]]*2 + [cfg["global_capacity"]]*2,
                               (768, 1152, 768, 1152)):
        banks[0].extend(torch.randn(rows, dim, generator=rng) * 0.11)


def flush_banks(model):
    for banks in model.banks():
        for bank in banks:
            bank.flush()


def gradients(model, scale):
    return torch.cat([p.grad.detach().flatten().cpu() / scale for p in model.parameters()
                      if p.grad is not None])


def bank_digest(model):
    digest = hashlib.sha256()
    for group in model.banks():
        for bank in group:
            for rows in bank.chunks(64):
                digest.update(rows.numpy().tobytes())
    return digest.hexdigest()


def smoke(output, cfg):
    queue_smoke()
    gpu_settings()
    config = profile(cfg["common"], smoke=True)
    inputs = input_batch(config)
    results, previous = [], None
    for name, switches in cfg["variants"].items():
        start = now()
        seed_all(config["seed"])
        path = output / name
        path.mkdir()
        digest = write_configuration(path, name, config, switches)
        model, _ = build_model(config, switches, path / "queues")
        model.cuda().train()
        fill_banks(model, config)
        with torch.cuda.amp.autocast():
            loss = model(*inputs)
        (loss * 128).backward()
        grad = gradients(model, 128)
        assert model.ifc_active == 1 and torch.isfinite(grad).all() and grad.norm() > 0
        value = loss.item()
        relative = discrepancy = 0.0
        if previous:
            discrepancy = abs(value - previous[0]) / abs(previous[0])
            relative = float((grad - previous[1]).norm() / previous[1].norm())
        bank_sha256 = bank_digest(model)
        exact_queue = name != "MEM5" or (bank_sha256 == previous[2] and discrepancy == 0 and relative < 1e-6)
        passed = math.isfinite(value) and discrepancy < 0.005 and relative < 0.02 and exact_queue
        results.append(dict(variant=name, parent=f"MEM{int(name[-1])-1}" if previous else "",
                            loss=value, loss_relative_delta=discrepancy, gradient_relative_l2=relative,
                            precision="AMP_FP16", ifc_active=model.ifc_active, bank_sha256=bank_sha256,
                            status="PASS" if passed else "FAIL",
                            configuration_sha256=digest, start=start, end=now()))
        if passed:
            (path / "SUCCESS").write_text(digest + "\n")
        print(results[-1], flush=True)
        previous = value, grad, bank_sha256
        del model, loss
        torch.cuda.empty_cache()
    csv_file(output / "smoke.csv", results)
    if not all(row["status"] == "PASS" for row in results):
        raise SystemExit("Controlled smoke comparison failed; see smoke.csv")


def small_worker(name, output, cfg):
    common, switches = profile(cfg["common"], smoke=False), cfg["variants"][name]
    digest = write_configuration(output, name, common, switches)
    seed_all(common["seed"])
    gpu_settings()
    started = now()
    fs_start = proc_io()
    start = time.perf_counter()
    result = dict(variant=name, configuration_sha256=digest, start=started, status="OK",
                  batch_size=common["batch_size"], valid_patches=common["batch_size"] *
                  (common["tokens"] - common["tokens"] // 32))
    try:
        model, _ = build_model(common, switches, output / "queues")
        model.cuda().train()
        fill_banks(model, common)
        batch = input_batch(common)
        optimizer = torch.optim.AdamW(model.parameters(), lr=common["lr"], betas=(0.9, 0.95))
        scaler = torch.cuda.amp.GradScaler(init_scale=128)
        records = []
        for step in range(common["warmups"] + common["measured_iterations"]):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            io_before = proc_io()
            t0 = time.perf_counter()
            with torch.cuda.amp.autocast():
                loss = model(*batch)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            if not math.isfinite(loss.item()) or scaler.get_scale() < scale_before:
                raise RuntimeError(f"Non-finite step or skipped optimizer update at {step}")
            if step >= common["warmups"]:
                records.append(dict(iteration=step, seconds=seconds, loss=loss.item(),
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                    **io_delta(io_before, proc_io())))
            del loss
        flush_start = time.perf_counter()
        io_before_flush = proc_io()
        flush_banks(model)
        flush_seconds = time.perf_counter() - flush_start
        flush_io = io_delta(io_before_flush, proc_io())
        if model.ifc_active != common["warmups"] + common["measured_iterations"]:
            raise RuntimeError("IFC must be active in all benchmark iterations")
        csv_file(output / "iterations.csv", records)
        seconds = median(row["seconds"] for row in records)
        result.update(seconds_per_iteration=seconds, samples_per_second=common["batch_size"]/seconds,
                      peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in records),
                      peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in records),
                      measured_read_bytes=sum(row["read_bytes"] for row in records),
                      measured_write_bytes=sum(row["write_bytes"] for row in records),
                      flush_seconds=flush_seconds, flush_read_bytes=flush_io["read_bytes"],
                      flush_write_bytes=flush_io["write_bytes"], ifc_active=model.ifc_active)
        (output / "SUCCESS").write_text(digest + "\n")
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="OOM", error=str(error))
    result.update(wall_seconds=time.perf_counter() - start, peak_cpu_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  **io_delta(fs_start, proc_io()), end=now(), i_auroc="Not Evaluated", p_auroc="Not Evaluated",
                  aupro="Not Evaluated")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def benchmark(output, cfg):
    rows = []
    for name in cfg["variants"]:
        path = output / name
        subprocess.run([sys.executable, __file__, "_worker", "--variant", name, "--output", str(path)], check=True)
        row = json.loads((path / "result.json").read_text())
        if rows and row["status"] == rows[-1]["status"] == "OK":
            for key in ("peak_allocated_bytes", "peak_reserved_bytes", "peak_cpu_rss_bytes",
                        "seconds_per_iteration", "samples_per_second", "wall_seconds", "read_bytes", "write_bytes"):
                old = rows[-1][key]
                row[f"{key}_delta"] = row[key] - old
                row[f"{key}_delta_pct"] = 100 * (row[key] - old)/old if old else ""
        row["parent"] = rows[-1]["variant"] if rows else ""
        rows.append(row)
        print(name, row["status"], flush=True)
    csv_file(output / "benchmark.csv", rows)


def train(name, output, cfg):
    common, switches = cfg["common"], cfg["variants"][name]
    digest = write_configuration(output, name, common, switches)
    seed_all(common["seed"])
    gpu_settings()
    model, r2c = build_model(common, switches, output / "queues")
    from data.mvtec3d import MVTec3DTrainFeaturesALL
    from engine_fusion_pretrain_r2c import train_one_epoch

    dataset = MVTec3DTrainFeaturesALL(class_name="bagel", img_size=224)
    if len(dataset) != 2656:
        raise ValueError(f"Expected 2,656 joint-training samples, found {len(dataset)}")
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0, seed=common["seed"], shuffle=True)
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=common["batch_size"], drop_last=True)
    model.cuda()
    backbone = r2c.Model().cuda().eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=common["lr"], betas=(0.9, 0.95))
    scaler = r2c.NativeScaler()
    settings = SimpleNamespace(**common, epochs=common["scheduler_epochs"])
    rows = []
    for epoch in range(common["training_epochs"]):
        sampler.set_epoch(epoch)
        io_before = proc_io()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        stats = train_one_epoch(model, loader, optimizer, torch.device("cuda"), epoch, scaler,
                                model_backbone=backbone, args=settings)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        rows.append(dict(epoch=epoch, **stats, seconds=elapsed, seconds_per_iteration=elapsed / len(loader),
                         samples_per_second=len(loader)*common["batch_size"]/elapsed,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         peak_cpu_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         **io_delta(io_before, proc_io()), ifc_active_total=model.ifc_active))
        csv_file(output / "training.csv", rows)
        temp = output / f"epoch{epoch}.pkl.tmp"
        torch.save(model.state_dict(), temp)
        temp.replace(output / f"epoch{epoch}.pkl")
    flush_banks(model)
    final = output / "final_checkpoint.pkl"
    final.hardlink_to(output / f"epoch{common['training_epochs'] - 1}.pkl")
    checksum = hashlib.sha256()
    with final.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    (output / "checkpoint.sha256").write_text(f"{checksum.hexdigest()}  final_checkpoint.pkl\n")
    (output / "SUCCESS").write_text(digest + "\n")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "smoke", "benchmark", "train", "_worker"))
    parser.add_argument("--variant", choices=cfg["variants"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "audit":
        queue_smoke()
        return
    if args.mode in ("train", "_worker") and not args.variant:
        parser.error("--variant is required")
    if args.mode == "train" and args.output is None:
        parser.error("--output is required for training")
    output = (args.output or HERE / args.mode).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.mode in ("train", "_worker"):
        os.environ.setdefault("LSFA_DATASET_ROOT", str(WORKSPACE / "datasets/mvtec3d_preprocessed"))
        if args.mode == "train":
            train(args.variant, output, cfg)
        else:
            small_worker(args.variant, output, cfg)
    elif args.mode == "smoke":
        smoke(output, cfg)
    else:
        benchmark(output, cfg)


if __name__ == "__main__":
    main()
