"""Offline fixed-V6 image-level inference ablation."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1]
PATCH = WORK / "LSFA/PatchCore"
RUNS = PATCH / "experiments"
CAL = RUNS / "v6_calibration"
DIAG = RUNS / "v6_score_diagnostics"
PROJECT = OUT.parent
sys.path.insert(0, str(PATCH))
from score_calibration import ModalityScoreFusion

PARENT = {"INF0": "", "INF3": "INF0", "INF4": "INF3", "INF5": "INF4", "INF6": "INF4"}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def pair_scores(data):
    values = np.asarray([[float(r[k]) for k in ("xyz_score", "rgb_score", "fused_score")] for r in data])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    return values.T


def analyze():
    verified = {(r["category"], r["sample_id"]): r
                for r in rows(PROJECT / "00_inventory/V6_score_matched_predictions.csv")}
    hashes = {r["category"]: r["sha256"] for r in rows(PROJECT / "00_inventory/step2_checkpoint_verification.csv")
              if r["model"] == "V6"}
    historical = {r["Category"]: r for r in rows(CAL / "all_classes_metrics.csv")}
    metrics, scores, provenance, changes = [], [], [], []
    for cls, digest in sorted(hashes.items()):
        folder = CAL / cls
        diag = DIAG / cls / "epoch19"
        sidecar = WORK / f"LSFA/Adaptation/experiments/v6_convergence/{cls}/checkpoint.sha256"
        log = (folder / "run.log").read_text()
        records = [sidecar.read_text().split()[0], diag.joinpath("checkpoint.sha256").read_text().split()[0],
                   historical[cls]["Checkpoint_SHA256"]]
        if set(records) != {digest} or f"Checkpoint SHA256: {digest}" not in log:
            raise ValueError(f"Checkpoint lineage mismatch: {cls}")
        if not all(s in log for s in ("Independent Norm: False", "Independent Coreset: False")):
            raise ValueError(f"Unexpected configuration: {cls}")
        train = rows(folder / "validation_scores.csv")
        test = rows(folder / "test_scores.csv")
        x_v, r_v, f_v = pair_scores(train)
        x, r, f = pair_scores(test)
        for split, data in (("validation", train), ("test", test)):
            ids = [row["sample_id"] for row in data]
            dataset = WORK / f"datasets/mvtec3d_preprocessed/{cls}/{split}"
            ground_ids = {f"{p.parent.parent.name}/{p.stem}" for p in dataset.glob("*/rgb/*.png")}
            if len(set(ids)) != len(ids) or set(ids) != ground_ids:
                raise ValueError(f"Invalid IDs for {cls}/{split}")
            if split == "validation" and any(not s.startswith("good/") or row["label"] != "0"
                                              for s, row in zip(ids, data)):
                raise ValueError(f"Invalid Normal Validation labels for {cls}")
        for sample in test:
            saved = verified[cls, sample["sample_id"]]
            if sample["label"] != saved["label"] or saved["checkpoint_sha256"] != digest:
                raise ValueError(f"Verified manifest mismatch for {cls}")
            np.testing.assert_allclose(float(sample["fused_score"]), float(saved["fused_score"]), atol=1e-7, rtol=1e-6)
        # Preserve the fitted SVM coefficients and change only its RGB input multiplier.
        coeff = next(v for v in rows(diag / "fuser_coefficients.csv") if v["fuser"] == "detect_fuser")
        wx, wr = float(coeff["xyz_coef"]), float(coeff["rgb_coef"])
        residual = np.r_[f_v - (wx*x_v + wr*0.1*r_v), f - (wx*x + wr*0.1*r)]
        max_deviation = float(np.max(np.abs(residual - np.median(residual))))
        if max_deviation > 1e-5:
            raise ValueError(f"F0 linear fuser provenance mismatch for {cls}: {max_deviation}")
        configs = {
            "INF0": (f_v, f),
            "INF3": (f_v + 0.9*wr*r_v, f + 0.9*wr*r),
            "INF4": ((x_v+r_v)/2, (x+r)/2),
        }
        for variant, method, prior in [("INF5", "zscore", "F2"), ("INF6", "robust", "F3")]:
            cal = ModalityScoreFusion(method=method, alpha=0.5).fit(x_v, r_v)
            val_score, test_score = cal.transform(x_v, r_v), cal.transform(x, r)
            np.testing.assert_allclose(test_score, [float(row[f"{prior}_score"]) for row in test], rtol=1e-10, atol=1e-10)
            configs[variant] = val_score, test_score
        label = np.array([int(row["label"]) for row in test])
        per_class = {}
        for variant, (normals, values) in configs.items():
            threshold = float(np.quantile(normals, .95))
            pred = values > threshold
            counts = [int(mask.sum()) for mask in (pred & (label == 1), ~pred & (label == 0),
                                                   pred & (label == 0), ~pred & (label == 1))]
            auc = 100 * roc_auc_score(label, values)
            if variant in ("INF0", "INF5", "INF6"):
                expected = historical[cls][{"INF0":"F0", "INF5":"F2", "INF6":"F3"}[variant]]
                np.testing.assert_allclose(auc, float(expected), atol=1e-9, rtol=0)
            parent = PARENT[variant]
            metrics.append(dict(category=cls, variant=variant, parent=parent, checkpoint_sha256=digest,
                                n_validation=len(train), n_test=len(test), threshold_p95=threshold,
                                i_auroc_pct=auc, delta_vs_parent_pp=auc-per_class[parent][0] if parent else "",
                                tp=counts[0], tn=counts[1], fp=counts[2], fn=counts[3]))
            if parent:
                previous = per_class[parent][1] == label
                current = pred == label
                for tag, mask in (("regression", previous & ~current), ("improvement", ~previous & current)):
                    for idx in np.where(mask)[0]:
                        changes.append(dict(category=cls, sample_id=test[idx]["sample_id"], variant=variant,
                                            parent=parent, label=label[idx], change=tag, score=values[idx],
                                            threshold=threshold))
            per_class[variant] = auc, pred
            for split, data, vals in (("validation", train, normals), ("test", test, values)):
                scores.extend(dict(category=cls, sample_id=row["sample_id"], label=row["label"],
                                   variant=variant, split=split, score=value) for row,value in zip(data, vals))
        provenance.append(dict(category=cls, checkpoint_sha256=digest, fuser_xyz_coef=wx, fuser_rgb_coef=wr,
                               affine_f0_max_abs_residual=max_deviation,
                               input_dir=folder.relative_to(WORK).as_posix(),
                               test_score_sha256=hashlib.sha256((folder/"test_scores.csv").read_bytes()).hexdigest(),
                               validation_score_sha256=hashlib.sha256((folder/"validation_scores.csv").read_bytes()).hexdigest()))
        print(f"{cls}: verified {len(train)} normal and {len(test)} test rows; F0 residual {max_deviation:.2g}")
    assert len(hashes) == 10 and len(verified) == 1197
    assert sum(row["n_validation"] for row in metrics if row["variant"]=="INF0") == 294
    summary = []
    for variant, parent in PARENT.items():
        group = [r for r in metrics if r["variant"] == variant]
        summary.append(dict(variant=variant, parent=parent, macro_i_auroc_pct=mean(r["i_auroc_pct"] for r in group),
                            delta_vs_parent_pp=mean(r["delta_vs_parent_pp"] for r in group) if parent else "",
                            **{k: sum(r[k] for r in group) for k in ("tp","tn","fp","fn")}))
    for name, data in (("image_per_class",metrics), ("image_summary",summary), ("image_scores",scores),
                       ("image_threshold_changes",changes), ("image_provenance",provenance)):
        save(OUT / f"{name}.csv", data)
    fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
    ax.bar([r["variant"] for r in summary], [r["macro_i_auroc_pct"] for r in summary], color="#386c85")
    ax.set(ylabel="Macro I-AUROC (%)",title="Fixed V6 Adapter · Image-level ablation")
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
    ax.set_ylim(0,105)
    fig.savefig(OUT/"image_macro_auroc.png",dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
    for cls in sorted(hashes):
        series = [r["delta_vs_parent_pp"] for r in metrics if r["category"] == cls and r["parent"]]
        ax.plot(list(PARENT)[1:],series,"o-",label=cls)
    ax.axhline(0,color="black",linewidth=.7)
    ax.set(ylabel="Δ I-AUROC vs parent (percentage points)",title="Per-class change")
    ax.legend(ncol=2,fontsize=8)
    fig.savefig(OUT/"image_per_class_delta.png",dpi=150)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    analyze()
