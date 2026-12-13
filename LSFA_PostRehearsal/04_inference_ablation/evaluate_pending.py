"""Run one class for the remaining fixed-V6 INF1, INF2, or INF7 ablation."""
import argparse
import os
import resource
import time
from datetime import datetime
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from analyze_image import CAL, DIAG, PATCH, PROJECT, WORK, rows, save
from utils.au_pro_util import calculate_au_pro
from run_artifacts import digest, finish, verify, save_map

CLASSES = tuple(sorted(p.name for p in CAL.iterdir() if (p / "SUCCESS").exists()))


class PixelZScore:
    """Fit map statistics from normal validation pixels with bounded memory."""

    def __init__(self):
        self.count = 0
        self.sums = np.zeros(2)
        self.squares = np.zeros(2)

    def update(self, maps):
        pixels = self.pixels(maps)
        self.count += pixels.shape[1]
        self.sums += pixels.sum(axis=1)
        self.squares += (pixels**2).sum(axis=1)

    @staticmethod
    def pixels(maps):
        pixels = np.stack([maps["xyz"], maps["rgb"]]).astype(np.float64).reshape(2, -1)
        if not np.isfinite(pixels).all():
            raise ValueError("Nonfinite modality pixels")
        return pixels

    def parameters(self):
        if not self.count:
            raise ValueError("No normal validation pixels")
        center = self.sums / self.count
        scale = np.sqrt(np.maximum(0, self.squares / self.count - center**2))
        if not np.isfinite(scale).all() or (scale <= 1e-12).any():
            raise ValueError("Invalid normal validation pixel variance")
        return center, scale

    def transform(self, maps, weights):
        center, scale = self.parameters()
        standardized = (self.pixels(maps) - center[:,None]) / scale[:,None]
        return (weights @ standardized).reshape(maps["xyz"].shape)


def pixel_metrics(masks, maps):
    pixels = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                           np.concatenate([a.ravel() for a in maps]))
    pro, _ = calculate_au_pro(masks, maps)
    return dict(p_auroc_pct=100*pixels, aupro_pct=100*pro)


def reference_pixel():
    output = []
    for cls in CLASSES:
        diag = DIAG / cls / "epoch19"
        report = (diag / "metrics.txt").read_text()
        matches = re.search(r"Pixel ROCAUC:\s*([0-9.]+).*AU-PRO:\s*([0-9.]+)", report)
        if not matches:
            raise ValueError(f"No historical pixel metrics: {cls}")
        output.append(dict(category=cls, variant="INF0", parent="", precision="original metrics log display",
                           p_auroc_pct=100*float(matches[1]), aupro_pct=100*float(matches[2]),
                           checkpoint_sha256=(diag/"checkpoint.sha256").read_text().split()[0]))
    return output


def smoke(output):
    calibration = PixelZScore()
    x = np.arange(64, dtype=np.float32).reshape(8,8)
    maps = dict(xyz=x, rgb=2*x+10)
    calibration.update(maps)
    calibration.update(dict(xyz=x+4,rgb=2*x+18))
    center, scale = calibration.parameters()
    expected = np.stack([np.r_[x.ravel(),x.ravel()+4],np.r_[2*x.ravel()+10,2*x.ravel()+18]])
    np.testing.assert_allclose(center, expected.mean(axis=1))
    np.testing.assert_allclose(scale, expected.std(axis=1))
    result = calibration.transform(maps,np.array([.25,.75]))
    assert result.shape == x.shape and np.isfinite(result).all()
    masks = [np.zeros_like(x, dtype=np.uint8), (x > 32).astype(np.uint8)]
    metrics = pixel_metrics(masks, [result - 5, result])
    assert metrics["p_auroc_pct"] == 100 and np.isfinite(metrics["aupro_pct"])
    baseline = reference_pixel()
    save(output / "pixel_historical_baseline.csv", baseline)
    fig, ax = plt.subplots(figsize=(9,4),layout="constrained")
    ax.plot([r["category"] for r in baseline],[r["p_auroc_pct"] for r in baseline],"o-",label="P-AUROC")
    ax.plot([r["category"] for r in baseline],[r["aupro_pct"] for r in baseline],"s-",label="AUPRO")
    ax.tick_params(axis="x",rotation=27)
    ax.set(ylabel="Metric (%)", title="Historical INF0 · original fused maps")
    ax.legend()
    fig.savefig(output / "pixel_historical_baseline.png", dpi=150)
    plt.close(fig)
    print("PASS: pixel moment accumulation, transformation, pixel ROC-AUC/AUPRO; exported historical INF0.")


def score_row(scores, path):
    sample_id = f"{path.parent.parent.name}/{path.stem}"
    return {"sample_id":sample_id, **{key:scores[key] for key in ("label","xyz_score","rgb_score","fused_score")}}


def verify_reference(samples, name, cls):
    reference = {r["sample_id"]:r for r in rows(CAL/cls/f"{name}_scores.csv")}
    if len(samples) != len(reference) or {r["sample_id"] for r in samples} != reference.keys():
        raise ValueError(f"Unexpected {name} coverage for {cls}")
    for sample in samples:
        expected = reference[sample["sample_id"]]
        if int(expected["label"]) != int(sample["label"]):
            raise ValueError(f"Unexpected label: {sample['sample_id']}")
        for key in ("xyz_score","rgb_score","fused_score"):
            if not math.isclose(float(expected[key]), float(sample[key]), abs_tol=1e-7, rel_tol=1e-6):
                raise ValueError(f"Original inference diverged at {sample['sample_id']} ({key})")


def pixel_cases(output, cases, limits):
    for kind, pick in (("good", max), ("failure", min)):
        eligible = [r for r in cases if (r["delta"] > 0 if kind == "good" else r["delta"] < 0)]
        if not eligible:
            continue
        row = pick(eligible, key=lambda r:r["delta"])
        row["selected_case"] = kind
        with np.load(output / row["raw_npz"]) as artifact:
            fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
            for ax, (key, title) in zip(axes.flat, (
                    ("rgb_image","Original RGB"), ("gt_mask","GT"), ("rgb","RGB-only"), ("xyz","XYZ-only"),
                    ("fused","Original fusion"), ("calibrated","Calibrated fusion"))):
                options = dict(cmap="inferno", vmin=limits[key][0], vmax=limits[key][1]) if key in limits else {}
                if key == "gt_mask":
                    options = dict(cmap="gray", vmin=0, vmax=1)
                im = ax.imshow(artifact[key], **options)
                ax.set_title(title)
                ax.axis("off")
                if key in limits:
                    fig.colorbar(im, ax=ax, shrink=.75)
            fig.suptitle(f"{kind.title()} · {row['sample_id']} · pixel AUC Δ {100*row['delta']:+.2f} pp")
            fig.savefig(output/f"{kind}_before_after.png", dpi=150)
            plt.close(fig)
    save(output/"cases.csv", cases)


def run_configuration(variant, cls):
    checkpoint = WORK/f"LSFA/Adaptation/experiments/v6_convergence/{cls}/final_checkpoint.pkl"
    checksum = digest(checkpoint)
    expected = next(r["sha256"] for r in rows(PROJECT/"00_inventory/step2_checkpoint_verification.csv")
                    if r["model"]=="V6" and r["category"]==cls)
    if checksum != expected:
        raise ValueError("Adapter checkpoint checksum differs from verified INF0")
    sources = (Path(__file__).resolve(), Path(__file__).with_name("run_artifacts.py"),
               PATCH/"feature_extractors/features_double_lib.py", PATCH/"evaluate_v6_calibration.py",
               PATCH/"m3dm_runner.py", PATCH/"utils/utils.py", PATCH/"data/mvtec3d.py",
               PROJECT/"01_qualitative/export_raw_maps.py", CAL/cls/"validation_scores.csv",
               CAL/cls/"test_scores.csv")
    return checkpoint, dict(variant=variant, parent="INF0-paired" if variant=="INF7" else "INF0",
        category=cls, checkpoint_sha256=checksum, independent_norm=variant=="INF1",
        independent_coreset=variant=="INF2", seed=0, backbone="DINO ViT-B/8 + Point-MAE",
        max_sample=400, image_size=224, coreset_fraction=.1,
        pixel_calibration="normal-only Z-score, frozen segmentation coefficients" if variant=="INF7" else "",
        source_sha256={p.relative_to(WORK).as_posix(): digest(p) for p in sources})


def run(variant, cls, output, configuration, checkpoint):
    import torch
    from evaluate_v6_calibration import (
        CLASSES as class_order, M3DM, check_inference_mode, clear_history, get_data_loader, get_validation_loader,
    )
    sys.path.insert(0, str(PROJECT/"01_qualitative"))
    from export_raw_maps import collect_maps, load_rgb

    checksum = configuration["checkpoint_sha256"]
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(PATCH)
    args = argparse.Namespace(
        method_name="DINO+Point_MAE", memory_bank="multiple", rgb_backbone_name="vit_base_patch8_224_dino",
        xyz_backbone_name="Point_MAE", fusion_module_path="checkpoints/checkpoint-0.pth", group_size=128,
        num_group=1024, classname=class_order.index(cls), epoch=19, max_sample=400, save_feature=False,
        disable_adapter=False, independent_norm=variant=="INF1", independent_coreset=variant=="INF2",
        weightpath=str(checkpoint), modality="xyz", caption=variant, accfile=str(output/"unused_acc.txt"),
        score_diagnostics=str(output),
    )
    config_file = output/"configuration.json"
    config_file.write_text(json.dumps(configuration, indent=2, sort_keys=True)+"\n")
    print(config_file.read_text(),flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started_at = datetime.now().astimezone().isoformat()
    started = time.perf_counter()
    runner = M3DM(args)
    runner.fit(cls)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    method = runner.methods[args.method_name]
    check_inference_mode(method)
    fit = PixelZScore()
    pixel = variant=="INF7"
    weights = np.asarray(method.seg_fuser.coef_).reshape(2) * np.array([1,.1])
    validation, test, masks, baseline, transformed = [], [], [], [], []
    raw_index, cases, normal_paths = [], [], []
    with torch.no_grad():
        for batch in get_validation_loader(cls):
            maps,mask,_,scores,path=collect_maps(method,batch,clear_history)
            if scores["label"]!=0 or mask.any():
                raise ValueError("Expected normal validation only")
            validation.append(score_row(scores,path))
            if pixel:
                fit.update(maps)
                sid = validation[-1]["sample_id"]
                raw = save_map(output, "validation", sid, checksum, maps, mask, load_rgb(path, mask.shape))
                normal_paths.append(raw)
                raw_index.append(dict(split="validation", sample_id=sid, checkpoint_sha256=checksum, raw_npz=raw))
        normal_ids = {r["sample_id"] for r in rows(CAL/cls/"validation_scores.csv")}
        if len(validation) != len(normal_ids) or {r["sample_id"] for r in validation} != normal_ids:
            raise ValueError("Normal Validation IDs differ from INF0")
        if pixel:
            verify_reference(validation,"validation",cls)
            center,scale=fit.parameters()
            normal_moments = {k: np.zeros(3) for k in ("rgb","xyz","fused","calibrated")}
            for raw in normal_paths:
                with np.load(output/raw) as data:
                    for key in normal_moments:
                        array = np.asarray(fit.transform(data, weights) if key == "calibrated" else data[key],
                                           dtype=np.float64)
                        normal_moments[key] += [array.size, array.sum(), (array**2).sum()]
            limits = {}
            for key,(n,total,square) in normal_moments.items():
                mu = total/n
                width = max(1e-12, float(np.sqrt(max(0, square/n-mu**2)))) * 3
                limits[key] = [mu-width,mu+width]
            (output/"pixel_parameters.json").write_text(json.dumps(dict(center=center.tolist(),scale=scale.tolist(),
                       effective_xyz_rgb_weights=weights.tolist(), n_normal_pixels=fit.count, normal_color_limits=limits),indent=2)+"\n")
        for batch in get_data_loader("test",class_name=cls,img_size=224):
            maps,mask,_,scores,path=collect_maps(method,batch,clear_history)
            row=score_row(scores,path)
            test.append(row)
            masks.append(mask)
            baseline.append(maps["fused"])
            if pixel:
                calibrated = fit.transform(maps, weights)
                transformed.append(calibrated)
                sid = row["sample_id"]
                raw = save_map(output, "test", sid, checksum, maps, mask, load_rgb(path, mask.shape), calibrated)
                raw_index.append(dict(split="test", sample_id=sid, checkpoint_sha256=checksum, raw_npz=raw))
                if mask.any() and not mask.all():
                    before = roc_auc_score(mask.ravel(), maps["fused"].ravel())
                    after = roc_auc_score(mask.ravel(), calibrated.ravel())
                    cases.append(dict(sample_id=sid, original_pixel_auc=before, calibrated_pixel_auc=after,
                                      delta=after-before, selected_case="", raw_npz=raw))
    expected_ids = {r["sample_id"]:int(r["label"]) for r in rows(CAL/cls/"test_scores.csv")}
    if len(test)!=len(expected_ids) or {r["sample_id"]:int(r["label"]) for r in test}!=expected_ids:
        raise ValueError("Dataset coverage differs from INF0")
    if pixel:
        verify_reference(test,"test",cls)
        save(output/"raw_index.csv", raw_index)
        pixel_cases(output, cases, limits)
    save(output/"validation_scores.csv",validation)
    save(output/"test_scores.csv",test)
    label=np.array([int(r["label"]) for r in test])
    values=np.array([r["fused_score"] for r in test])
    nrows = []
    if pixel:
        nrows.append(dict(category=cls,variant="INF0-paired",parent="",**pixel_metrics(masks,baseline)))
        nrows.append(dict(category=cls,variant=variant,parent="INF0-paired",**pixel_metrics(masks,transformed)))
    else:
        threshold=float(np.quantile([r["fused_score"] for r in validation],.95))
        pred=values>threshold
        save(output/"image_metrics.csv",[dict(category=cls,variant=variant,parent="INF0",
             i_auroc_pct=100*roc_auc_score(label,values),threshold=threshold,
             tp=int((pred&(label==1)).sum()),tn=int((~pred&(label==0)).sum()),
             fp=int((pred&(label==0)).sum()),fn=int((~pred&(label==1)).sum()))])
        nrows.append(dict(category=cls,variant=variant,parent="INF0",**pixel_metrics(masks,baseline)))
    save(output/"pixel_metrics.csv",nrows)
    torch.cuda.synchronize()
    save(output/"efficiency.csv",[dict(category=cls,variant=variant,checkpoint_sha256=checksum,
         xyz_bank_rows=method.patch_xyz_lib.shape[0],rgb_bank_rows=method.patch_rgb_lib.shape[0],
         peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
         peak_cpu_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         bank_fit_seconds=fit_seconds,evaluation_seconds=time.perf_counter()-started-fit_seconds,
         started_at=started_at,finished_at=datetime.now().astimezone().isoformat())])
    finish(output,config_file)
    print(json.dumps(nrows,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--gpu-smoke",action="store_true")
    parser.add_argument("--variant",choices=("INF1","INF2","INF7"))
    parser.add_argument("--category",choices=CLASSES)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if args.gpu_smoke:
        import torch
        from evaluate_v6_calibration import M3DM, get_validation_loader
        batch = next(iter(get_validation_loader("bagel")))
        depth = batch[0][2][0,0].cuda()
        scores = (depth.square() + 1).cpu().numpy()
        cal = PixelZScore()
        cal.update(dict(xyz=scores, rgb=depth.cpu().numpy()))
        assert np.isfinite(cal.transform(dict(xyz=scores,rgb=depth.cpu().numpy()), np.array([.5,.5]))).all()
        print("PASS: production imports, real Bagel validation loader, CUDA tensor path and pixel transform; no bank fit.")
        return
    if args.smoke_test:
        smoke(output)
        return
    if not args.variant or not args.category:
        parser.error("--variant and --category are required")
    checkpoint, configuration = run_configuration(args.variant,args.category)
    if args.verify_only or output.exists():
        verify(output,configuration)
        print("Verified completed run; skipped.")
        return
    run(args.variant,args.category,output,configuration,checkpoint)


if __name__=="__main__":
    main()
