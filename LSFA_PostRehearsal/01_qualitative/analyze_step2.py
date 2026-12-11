"""Verify existing LSFA predictions and produce the Step 2 qualitative outputs."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT.parent
OUT = PROJECT / "01_qualitative"
INVENTORY = PROJECT / "00_inventory"
FIGURES = PROJECT / "09_figures"
DATA = WORK / "datasets/mvtec3d_preprocessed"
CAL = WORK / "LSFA/PatchCore/experiments/v6_calibration"
V6 = WORK / "LSFA/Adaptation/experiments/v6_convergence"
R1 = WORK / "LSFA_REPRO_R1/PatchCore/experiments/r1_evaluation/20261203_205056"
R1_WEIGHT = WORK / "LSFA_REPRO_R1/Adaptation/experiments/r1_final/20261203_205056/final_checkpoint.pkl"
R1_HASH = "42a193d18fcd64e76380c0e2ceb7eaaed80e9a93b404f15a171bd545fe4edfa8"
METHODS = ("F0", "F2", "F3")
FOCUS = ("bagel", "cookie", "carrot", "potato", "tire", "foam", "cable_gland")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate sample key")
    return indexed


def manifest_key(row):
    return row["class"], row["defect_type"], Path(row["image_id"]).stem


def score_key(cls, row):
    defect, sample = row["sample_id"].split("/")
    return cls, defect, sample


def source_images(cls, split):
    return {
        (cls, p.parent.parent.name, p.stem): p
        for p in (DATA / cls / split).glob("*/rgb/*.png")
    }


def sha256(path):
    with path.open("rb") as stream:
        return hash_blocks(stream)


def hash_blocks(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def verify_hash(path, expected, source):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Checkpoint mismatch at {path} against {source}")
    return actual


def log_hash(path):
    with path.open() as stream:
        for line in stream:
            match = re.fullmatch(r"Checkpoint SHA256: ([0-9a-f]{64})\s*", line)
            if match:
                return match[1]
    raise ValueError(f"Missing checkpoint SHA256 in {path}")


def jpg_score(key, path, root):
    cls, defect, stem = key
    match = re.fullmatch(r"\[([^\]]+)\]_(.+)\.jpg", path.name)
    if (path.parent != root / cls / defect or not match or
            match[2] != f"{stem}.png" or not path.is_file()):
        raise ValueError(f"Invalid prediction path for {key}: {path}")
    score = float(match[1])
    if not math.isfinite(score):
        raise ValueError(f"Nonfinite prediction score: {path}")
    return score


def verify_predictions():
    provisional = index(read_csv(INVENTORY / "V6_provisional_predictions.csv"), manifest_key)
    recovered = index(read_csv(INVENTORY / "R1_recovered_predictions.csv"), manifest_key)
    v6_root = WORK / "LSFA/PatchCore/pred_maps"
    r1_root = WORK / "LSFA_REPRO_R1/PatchCore/pred_maps"
    r1_aucs = {r["Category"]: float(r["I-AUROC"]) for r in read_csv(R1 / "all_classes_metrics.csv")}
    r1_hash = verify_hash(R1_WEIGHT, R1_HASH, "Master Instruction")
    hashes, matches, samples, metrics, distributions = [], [], [], [], []
    classes = sorted(p.name for p in DATA.iterdir() if (p / "test").is_dir())
    if len(classes) != 10:
        raise ValueError(f"Unexpected dataset classes: {classes}")
    for cls in classes:
        cal_dir = CAL / cls
        sidecar = V6 / cls / "checkpoint.sha256"
        v6_hash = verify_hash(V6 / cls / "final_checkpoint.pkl", sidecar.read_text().split()[0], sidecar)
        r1_sidecar = R1 / cls / "checkpoint.sha256"
        if v6_hash != log_hash(cal_dir / "run.log") or r1_hash != r1_sidecar.read_text().split()[0]:
            raise ValueError(f"Evaluation checkpoint mismatch: {cls}")
        if not (cal_dir / "SUCCESS").exists() or not (R1 / cls / "SUCCESS").exists():
            raise ValueError(f"Incomplete historical evaluation: {cls}")
        hashes.extend([
            dict(model="V6", category=cls, sha256=v6_hash, evaluation_record=(cal_dir / "run.log").relative_to(WORK).as_posix()),
            dict(model="R1", category=cls, sha256=r1_hash, evaluation_record=r1_sidecar.relative_to(WORK).as_posix()),
        ])
        test = index(read_csv(cal_dir / "test_scores.csv"), lambda row: score_key(cls, row))
        valid = index(read_csv(cal_dir / "validation_scores.csv"), lambda row: score_key(cls, row))
        images = source_images(cls, "test")
        if test.keys() != images.keys() or valid.keys() != source_images(cls, "validation").keys():
            raise ValueError(f"Dataset and calibration sample IDs differ: {cls}")
        if any(int(row["label"]) != 0 or key[1] != "good" for key, row in valid.items()):
            raise ValueError(f"Non-normal validation data: {cls}")
        parameters = json.loads((cal_dir / "calibration_parameters.json").read_text())
        val_scores = get_scores(list(valid.values()), parameters, verify_export=False)
        test_scores = get_scores(list(test.values()), parameters, verify_export=True)
        thresholds = {name: float(np.quantile(val_scores[name], 0.95)) for name in METHODS}
        r1_values = []
        for i, (key, row) in enumerate(test.items()):
            category, defect, stem = key
            label = int(defect != "good")
            v6, r1 = provisional[key], recovered[key]
            if {int(m["label"]) for m in (row, v6, r1)} != {label}:
                raise ValueError(f"Label mismatch: {key}")
            candidate_paths = (v6_root / cls / defect).glob(f"*_{stem}.png.jpg")
            fused = float(row["fused_score"])
            hits = [p for p in candidate_paths if math.isclose(
                jpg_score(key, p, v6_root), fused, rel_tol=1e-6, abs_tol=1e-7)]
            if hits != [(WORK / v6["path"])]:
                raise ValueError(f"Expected one matching V6 JPG for {key}: {hits}")
            v6_score = jpg_score(key, hits[0], v6_root)
            r1_path = WORK / r1["path"]
            r1_score = jpg_score(key, r1_path, r1_root)
            if v6_score != float(v6["score"]) or r1_score != float(r1["score"]):
                raise ValueError(f"Manifest/JPG score mismatch: {key}")
            gt = images[key].parent.parent / "gt" / images[key].name
            if label and not gt.is_file():
                raise ValueError(f"Missing GT mask: {gt}")
            base = dict(category=category, defect_type=defect, sample_id=row["sample_id"], label=label)
            matches.append(dict(**base, path=hits[0].relative_to(WORK).as_posix(), filename_score=v6_score, fused_score=fused,
                                absolute_error=abs(v6_score - fused), checkpoint_sha256=v6_hash))
            sample = dict(**base, rgb_path=images[key].relative_to(WORK).as_posix(), gt_path=gt.relative_to(WORK).as_posix() if label else "",
                          v6_path=hits[0].relative_to(WORK).as_posix(), r1_path=r1_path.relative_to(WORK).as_posix(), r1_score=r1_score,
                          xyz_score=float(row["xyz_score"]), rgb_score=float(row["rgb_score"]))
            for name in METHODS:
                score = float(test_scores[name][i])
                threshold = thresholds[name]
                sample[f"{name}_score"] = score
                sample[f"{name}_threshold"] = threshold
                sample[f"{name}_result"] = outcome(label, score > threshold)
            sample["F2_modality_gap"] = abs(float(test_scores["F2_xyz"][i] - test_scores["F2_rgb"][i]))
            samples.append(sample)
            r1_values.append(r1_score)
        class_samples = samples[-len(test):]
        labels = [s["label"] for s in class_samples]
        auc = roc_auc_score(labels, r1_values) * 100
        if abs(auc - r1_aucs[cls]) > 0.05000001:
            raise ValueError(f"R1 I-AUROC differs from original log at displayed precision: {cls}")
        log = (R1 / cls / "metrics.txt").read_text()
        log_auc = float(re.search(r"Image ROCAUC:\s*([0-9.]+)", log)[1]) * 100
        with (R1 / cls / "evaluation.log").open() as stream:
            evaluation_aucs = {
                float(match[1]) * 100 for line in stream
                if (match := re.search(r"Image ROCAUC:\s*([0-9.]+)", line))
            }
        if not math.isclose(log_auc, r1_aucs[cls], abs_tol=1e-9) or not any(
                math.isclose(value, log_auc, abs_tol=1e-9) for value in evaluation_aucs):
            raise ValueError(f"R1 log and summary disagree: {cls}")
        for s in class_samples:
            s["r1_percentile"] = float(100 * np.mean(np.asarray(r1_values) <= s["r1_score"]))
        metrics.append(dict(category=cls, method="R1 ranking", n_validation="", threshold="",
                            **{k: "" for k in ("TP", "TN", "FP", "FN", "sensitivity", "specificity", "precision", "f1")},
                            i_auroc=auc))
        for name in METHODS:
            for distribution, scores in (
                ("Validation normal", val_scores[name]),
                ("Test normal", test_scores[name][np.asarray(labels) == 0]),
                ("Test anomaly", test_scores[name][np.asarray(labels) == 1]),
            ):
                distributions.append((cls, name, distribution, scores, thresholds[name]))
            metrics.append(metric_row(cls, name, class_samples, len(valid), thresholds[name]))
    keys = {(s["category"], *s["sample_id"].split("/")) for s in samples}
    if len(samples) != 1197 or keys != provisional.keys() or keys != recovered.keys():
        raise ValueError("Expected identical 1197-sample manifest coverage")
    if sum(len(d[3]) for d in distributions if d[1:3] == ("F0", "Validation normal")) != 294:
        raise ValueError("Expected 294 normal validation samples")
    write_csv(INVENTORY / "V6_score_matched_predictions.csv", matches)
    write_csv(INVENTORY / "step2_checkpoint_verification.csv", hashes)
    return samples, metrics, distributions, max(row["absolute_error"] for row in matches)


def get_scores(rows, parameters, verify_export):
    xyz, rgb = (np.array([float(row[f"{modal}_score"]) for row in rows]) for modal in ("xyz", "rgb"))
    values = {"F0": np.array([float(row["fused_score"]) for row in rows])}
    for name in ("F2", "F3"):
        p = parameters[name]
        x = (xyz - p["xyz_center"]) / p["xyz_scale"]
        r = (rgb - p["rgb_center"]) / p["rgb_scale"]
        values[name] = p["alpha"] * x + (1 - p["alpha"]) * r
        values[f"{name}_xyz"], values[f"{name}_rgb"] = x, r
        if verify_export:
            np.testing.assert_allclose(values[name], [float(row[f"{name}_score"]) for row in rows],
                                       rtol=1e-10, atol=1e-10)
    if not all(np.isfinite(scores).all() for scores in values.values()):
        raise ValueError("Nonfinite calibration scores")
    return values


def outcome(label, pred):
    return ("FN", "TP")[pred] if label else ("TN", "FP")[pred]


def metric_row(cls, name, samples, n_validation, threshold):
    results = [s[f"{name}_result"] for s in samples]
    tp, tn, fp, fn = (results.count(k) for k in ("TP", "TN", "FP", "FN"))
    divide = lambda a, b: a / b if b else ""
    auc = (100 * roc_auc_score([s["label"] for s in samples], [s[f"{name}_score"] for s in samples])
           if cls != "ALL (micro)" else "")
    return dict(category=cls, method=name, n_validation=n_validation, threshold=threshold,
                TP=tp, TN=tn, FP=fp, FN=fn, sensitivity=divide(tp, tp+fn), specificity=divide(tn, tn+fp),
                precision=divide(tp, tp+fp), f1=divide(2*tp, 2*tp+fp+fn), i_auroc=auc)


def select_cases(samples):
    selections = []
    for cls in FOCUS:
        group = [s for s in samples if s["category"] == cls]
        margin = lambda s, method: s[f"{method}_score"] - s[f"{method}_threshold"]
        for result, kind in (("TP", "good"), ("TN", "good"), ("FP", "failure"), ("FN", "failure")):
            candidates = [s for s in group if s["F2_result"] == result]
            if candidates:
                chosen = max(candidates, key=lambda s: abs(margin(s, "F2")))
                selections.append(dict(case=f"F2_{result}", group=kind, **chosen))
        selections.append(dict(case="near_F2_threshold", group="boundary",
                               **min(group, key=lambda s: abs(margin(s, "F2")))))
        for method in ("F2", "F3"):
            for before, after, kind in (("FN", "TP", "improved"), ("FP", "TN", "improved"),
                                         ("TP", "FN", "degraded"), ("TN", "FP", "degraded")):
                candidates = [s for s in group if s["F0_result"] == before and s[f"{method}_result"] == after]
                if candidates:
                    chosen = max(candidates, key=lambda s: abs(margin(s, method)))
                    selections.append(dict(case=f"{method}_{kind}_{before}_to_{after}", group=kind, **chosen))
        if cls == "potato":
            selections.append(dict(case="largest_F2_modality_gap", group="modality",
                                   **max(group, key=lambda s: s["F2_modality_gap"])))
    return selections


def case_figures(cases, sample_lookup):
    folder = FIGURES / "step2_cases"
    folder.mkdir(exist_ok=True)
    for key, reasons in cases.items():
        row = sample_lookup[key]
        cls, sample_id = key
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1, 1.1]})
        with Image.open(WORK / row["rgb_path"]) as img:
            axes[0, 0].imshow(np.array(img.convert("RGB")))
            shape = (img.height, img.width)
        mask = np.zeros(shape, dtype=np.uint8)
        if row["gt_path"]:
            with Image.open(WORK / row["gt_path"]) as gt:
                mask = np.array(gt.convert("L")) > 0
            if mask.shape != shape or not mask.any():
                raise ValueError(f"Unexpected ground truth mask: {row['gt_path']}")
        axes[0, 0].set_title("Dataset RGB")
        axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[0, 1].set_title("Ground truth mask")
        for ax, field, title in zip(axes[1], ("v6_path", "r1_path"), ("V6", "R1")):
            with Image.open(WORK / row[field]) as img:
                ax.imshow(np.array(img.convert("RGB")))
            ax.set_title(f"{title} original JPG and its own color scale")
        for ax in axes.flat:
            ax.axis("off")
        scores = " | ".join(f"{m}: {row[f'{m}_score']:.3f} ({row[f'{m}_result']})" for m in METHODS)
        fig.suptitle(f"{cls} / {sample_id} • {'Anomaly' if row['label'] else 'Normal'}\n"
                     f"V6 {scores} | R1 {row['r1_score']:.3f} (rank {row['r1_percentile']:.1f}%)\n"
                     + ", ".join(reasons), fontsize=10)
        fig.savefig(folder / f"{cls}_{sample_id.replace('/', '_')}.png", dpi=125)
        plt.close(fig)


def distribution_figures(distributions):
    fig, axes = plt.subplots(len(FOCUS), len(METHODS), figsize=(12, 16), constrained_layout=True)
    colors = {"Validation normal": "gray", "Test normal": "tab:blue", "Test anomaly": "tab:red"}
    for i, cls in enumerate(FOCUS):
        for j, name in enumerate(METHODS):
            ax = axes[i, j]
            for category, method, label, scores, threshold in distributions:
                if (category, method) != (cls, name):
                    continue
                ax.step(np.sort(scores), np.arange(1, len(scores) + 1) / len(scores),
                    where="post", color=colors[label], label=label)
            selected = next(d for d in distributions if d[:2] == (cls, name))
            ax.axvline(selected[4], color="black", linestyle="--", label="Validation P95")
            ax.set_title(f"{cls} · {name}", fontsize=9)
            ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=6)
    fig.supxlabel("Image-level score")
    fig.supylabel("Empirical cumulative probability")
    fig.savefig(FIGURES / "step2_score_distributions.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    return fig, axes


def main():
    samples, metrics, distributions, max_error = verify_predictions()
    for name in METHODS:
        metrics.append(metric_row("ALL (micro)", name, samples, 294, "class-specific P95"))
    write_csv(OUT / "threshold_metrics.csv", metrics)
    write_csv(OUT / "per_image_scores.csv", samples)
    selected = select_cases(samples)
    for row in selected:
        filename = f"{row['category']}_{row['sample_id'].replace('/', '_')}.png"
        row["figure"] = (FIGURES / "step2_cases" / filename).relative_to(WORK).as_posix()
    write_csv(OUT / "selected_cases.csv", selected)
    write_csv(OUT / "good_cases.csv", [s for s in selected if s["group"] in ("good", "improved")])
    write_csv(OUT / "failure_cases.csv", [s for s in selected if s["group"] in ("failure", "degraded")])
    cases = defaultdict(list)
    for s in selected:
        cases[s["category"], s["sample_id"]].append(s["case"])
    case_figures(cases, {(s["category"], s["sample_id"]): s for s in samples})
    fig, axes = distribution_figures(distributions)
    for ax, row in zip(axes, metrics[-3:]):
        matrix = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(samples))
        for (i, j), value in np.ndenumerate(np.asarray(matrix)):
            ax.text(j, i, str(value), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Anomaly"],
               yticklabels=["Normal", "Anomaly"], xlabel="Predicted", ylabel="Ground truth", title=row["method"])
    fig.savefig(FIGURES / "step2_confusion_matrices.png", dpi=150)
    plt.close(fig)
    print(json.dumps(dict(samples=len(samples), max_score_error=max_error, unique_case_figures=len(cases),
                          selection_rows=len(selected), micro=metrics[-3:]), indent=2))


if __name__ == "__main__":
    main()
