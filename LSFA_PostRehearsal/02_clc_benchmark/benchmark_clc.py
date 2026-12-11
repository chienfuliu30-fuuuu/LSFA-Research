"""Isolated V6 local CLC benchmark, with no training or checkpoint loading."""
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent / "LSFA/Adaptation"
sys.path.insert(0, str(SOURCE))
from chunked_clc import chunked_contrastive_loss

BATCHES = (2, 4, 8, 16)
TILES = (512, 1024, 2048, 4096)
DIM = 512
SEED = 0
TEMPERATURE = 1.0
PRECISIONS = ("FP32", "AMP_FP16")


def dense_loss(q, k, temperature, bidirectional):
    # Same einsum, diagonal targets, mean reduction and scaling as V6's dense branch.
    logits = torch.einsum("nc,mc->nm", F.normalize(q, dim=1), F.normalize(k, dim=1)) / temperature
    labels = torch.arange(q.shape[0], device=q.device)
    loss = F.cross_entropy(logits, labels)
    if bidirectional:
        loss = (loss + F.cross_entropy(logits.T, labels)) / 2
    return loss * (2 * temperature)


def loss_of(method, q, k, tile, temperature, bidirectional):
    if method == "dense":
        return dense_loss(q, k, temperature, bidirectional)
    return chunked_contrastive_loss(q, k, temperature=temperature, tile_size=tile,
                                    bidirectional=bidirectional)


def autocast(precision):
    return torch.autocast("cuda", dtype=torch.float16, enabled=precision == "AMP_FP16")


def random_features(n, dtype, width=DIM):
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    return tuple(torch.randn(n, width, device="cuda", generator=rng).to(dtype) for _ in range(2))


def relative_error(reference, result):
    return ((reference - result).norm() / reference.norm().clamp_min(1e-12)).item()


def equivalence(n, tile, precision, temperature, bidirectional):
    # Two small projection heads produce realistic autocast input dtypes.
    x, y = random_features(n, torch.float32, width=32)
    initial = random_features(DIM, torch.float32, width=32)
    runs = {}
    scale = 1024 if precision == "AMP_FP16" else 1
    for method in ("dense", "chunked"):
        weights = [w.clone().requires_grad_(True) for w in initial]
        with autocast(precision):
            q, k = (F.linear(features, weight) for features, weight in zip((x, y), weights))
            q.retain_grad()
            k.retain_grad()
            loss = loss_of(method, q, k, tile, temperature, bidirectional)
        (loss * scale).backward()
        gradients = [v.grad.float() / scale for v in (q, k)]
        # Apply one actual SGD update to the projection parameters.
        with torch.no_grad():
            for weight in weights:
                weight.grad.div_(scale)
            intended = torch.cat([-0.01 * weight.grad for weight in weights])
            torch.optim.SGD(weights, lr=0.01).step()
        updates = [w.detach() - w0 for w, w0 in zip(weights, initial)]
        runs[method] = loss.detach(), gradients, updates, intended
    ref, first, updates_ref, intended_ref = runs["dense"]
    result, second, updates, intended = runs["chunked"]
    row = dict(n=n, dim=DIM, tile=tile, precision=precision, temperature=temperature,
               bidirectional=bidirectional, dense_loss=ref.item(), chunked_loss=result.item(),
               loss_rel_error=relative_error(ref, result), grad_scale=scale,
               sgd_intended_update_rel_l2=relative_error(intended_ref, intended),
               sgd_update_rel_l2=relative_error(torch.cat(updates_ref), torch.cat(updates)),
               sgd_update_max_abs=(torch.cat(updates_ref) - torch.cat(updates)).abs().max().item())
    for name, a, b in zip(("q", "k"), first, second):
        row[f"{name}_grad_rel_l2"] = relative_error(a, b)
        row[f"{name}_grad_cosine"] = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        row[f"{name}_grad_max_abs"] = (a - b).abs().max().item()
    loss_tol, gradient_tol = (1e-3, 2e-2) if scale > 1 else (1e-5, 1e-4)
    update_tol = 2e-2 if scale > 1 else 1e-3
    numeric = (row["loss_rel_error"], row["q_grad_rel_l2"], row["k_grad_rel_l2"], row["sgd_intended_update_rel_l2"])
    row["status"] = ("PASS" if all(math.isfinite(v) for v in numeric) and numeric[0] < loss_tol
                     and max(numeric[1:3]) < gradient_tol and numeric[3] < update_tol else "FAIL")
    row["sgd_update_status"] = "PASS" if row["sgd_update_rel_l2"] < update_tol else "ABOVE_REL_TOL"
    return row


def measure(method, n, tile, precision, warmups, repeats):
    torch.cuda.empty_cache()
    q, k = random_features(n, torch.float16 if precision == "AMP_FP16" else torch.float32)
    q.requires_grad_(True)
    k.requires_grad_(True)
    scale = 1024 if precision == "AMP_FP16" else 1
    samples = []
    for i in range(warmups + repeats):
        q.grad = k.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        with autocast(precision):
            loss = loss_of(method, q, k, tile, TEMPERATURE, True)
        events[1].record()
        (loss * scale).backward()
        events[2].record()
        torch.cuda.synchronize()
        if i >= warmups:
            samples.append(dict(repeat=i - warmups + 1, forward_ms=events[0].elapsed_time(events[1]),
                                backward_ms=events[1].elapsed_time(events[2]), total_ms=events[0].elapsed_time(events[2]),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del loss
    return samples


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def timed_cases(cases, out, warmups, repeats):
    all_runs, summary = [], []
    for case in cases:
        key = case["method"], case["n_valid"], case["tile"], case["precision"]
        try:
            measurements = measure(*key, warmups, repeats)
        except torch.cuda.OutOfMemoryError as error:
            summary.append(dict(**case, status="OOM", error=str(error)))
        else:
            all_runs.extend(dict(**case, **row) for row in measurements)
            timings = {field: median(row[field] for row in measurements)
                       for field in ("forward_ms", "backward_ms", "total_ms")}
            peaks = {field: max(row[field] for row in measurements)
                     for field in ("peak_allocated_bytes", "peak_reserved_bytes")}
            summary.append(dict(**case, status="OK", **timings, **peaks))
        print(case["suite"], case["precision"], case["method"], case["n_valid"], case["tile"],
              summary[-1]["status"], flush=True)
    save_csv(out / "timing_repeats.csv", all_runs)
    save_csv(out / "timing_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "short"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--valid-counts", type=Path, help="Optional CSV with 16 valid_count values in fixed sample order")
    args = parser.parse_args()
    out = args.output or ROOT / args.mode
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output exists and is nonempty. Use --output for a fresh run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    counts = [1024] * 16
    source = "synthetic (1024 rows per sample)"
    if args.valid_counts:
        with args.valid_counts.open(newline="") as stream:
            counts = [int(row["valid_count"]) for row in csv.DictReader(stream)]
        if len(counts) != 16 or not all(1 <= count <= 3136 for count in counts):
            parser.error("Expected 16 values, each in [1, 3136]")
        source = str(args.valid_counts.resolve())
    warmups, repeats = 2, 4
    metadata = dict(mode=args.mode, seed=SEED, device=torch.cuda.get_device_name(),
                    torch_version=torch.__version__, cuda=torch.version.cuda, tf32=False,
                    per_sample_counts=counts, count_source=source, dim=DIM, warmups=warmups,
                    repeats=repeats, start=datetime.now().astimezone().isoformat(),
                    source_sha256={name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                                   for name in ("chunked_clc.py", "fusion_pretrain_v6.py")})
    metadata["configuration_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in metadata.items() if k != "start"}, sort_keys=True).encode()
        + Path(__file__).read_bytes()).hexdigest()
    (out / "configuration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.mode == "smoke":
        pairs = [(17, 8, temp, direction) for temp in (0.1, 1.0) for direction in (False, True)]
        pairs += [(2049, 2048, 1.0, True)]
    else:
        pairs = [(4353, tile, 1.0, True) for tile in TILES]
    eq = [equivalence(n, b, precision, temp, direction)
          for n, b, temp, direction in pairs for precision in PRECISIONS]
    save_csv(out / "equivalence.csv", eq)
    if any(row["status"] != "PASS" for row in eq):
        raise SystemExit(f"Numerical equivalence failed. See {out / 'equivalence.csv'}")
    if args.mode == "short":
        cases = [
            dict(suite="batch_scaling", method=method, batch_size=bs, n_valid=sum(counts[:bs]),
                 n_theoretical_max=bs * 3136, n_source=source, tile=2048 if method == "chunked" else 0,
                 precision=precision)
            for precision in PRECISIONS for bs in BATCHES for method in ("dense", "chunked")
        ]
        cases.extend(
            dict(suite="tile_sensitivity", method=method, batch_size="", n_valid=4353,
                 n_theoretical_max="", n_source="synthetic fixed N", tile=tile, precision=precision)
            for precision in PRECISIONS
            for method, tile in [("dense", 0), *(("chunked", b) for b in TILES)]
        )
        timed_cases(cases, out, warmups, repeats)
    metadata["end"] = datetime.now().astimezone().isoformat()
    (out / "configuration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "SUCCESS").write_text(metadata["configuration_sha256"] + "\n")
    print(f"{args.mode}: {len(eq)} equivalence cases passed. Outputs: {out}")


if __name__ == "__main__":
    main()
