from pathlib import Path
from collections import defaultdict
from datetime import datetime
from sklearn.metrics import roc_auc_score
import csv
import math
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "LSFA_PostRehearsal/00_inventory"

CLASSES = [
    "bagel", "cable_gland", "carrot", "cookie",
    "dowel", "foam", "peach", "potato",
    "rope", "tire"
]

CONFIGS = {
    "V6": {
        "repo": "LSFA",
        "evaluation": (
            ROOT / "LSFA/PatchCore/experiments"
            / "v6_convergence_evaluation"
        ),
    },
    "R1": {
        "repo": "LSFA_REPRO_R1",
        "evaluation": (
            ROOT / "LSFA_REPRO_R1/PatchCore/experiments"
            / "r1_evaluation/20261203_205056"
        ),
    },
}

recovered = []
summaries = []


def seconds_from_time(text):
    seconds = 0.0
    for value in text.split(":"):
        seconds = seconds * 60 + float(value)
    return seconds


for version, config in CONFIGS.items():

    print(f"\n========== {version} ==========")

    pred_root = (
        ROOT / config["repo"] / "PatchCore/pred_maps"
    )

    for cls in CLASSES:

        class_root = pred_root / cls
        eval_root = config["evaluation"] / cls
        log = eval_root / "evaluation.log"

        all_images = defaultdict(list)
        parse_errors = 0

        for p in sorted(class_root.glob("*/*")):

            if not p.is_file():
                continue

            if p.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            try:
                score_text, image_id = p.stem.split("_", 1)
                score = float(score_text.strip("[]"))

                if not math.isfinite(score):
                    raise ValueError("Non-finite score")

            except ValueError:
                parse_errors += 1
                continue

            key = (p.parent.name, image_id)

            all_images[key].append({
                "version": version,
                "class": cls,
                "defect_type": key[0],
                "image_id": image_id,
                "label": int(key[0] != "good"),
                "score": score,
                "mtime": p.stat().st_mtime,
                "path": p.relative_to(ROOT).as_posix(),
            })

        expected = len(all_images)

        summary = {
            "version": version,
            "class": cls,
            "expected_images": expected,
            "parse_errors": parse_errors,
            "recovered_images": 0,
            "duplicate_images": 0,
            "missing_images": expected,
            "recovered_auroc": "",
            "logged_auroc": "",
            "status": "",
        }

        if not log.is_file():

            summary["status"] = "LOG_MISSING"
            summaries.append(summary)

            print(f"{cls:14s} LOG_MISSING")
            print(f"  Expected: {log}")
            continue

        text = log.read_text(errors="ignore")

        elapsed = re.findall(
            r"Elapsed \(wall clock\) time "
            r"\(h:mm:ss or m:ss\):\s*([\d:.]+)",
            text
        )

        metric = re.findall(
            r"Image ROCAUC:\s*([\d.]+)",
            text
        )

        if not elapsed or not metric:

            summary["status"] = "LOG_INCOMPLETE"
            summaries.append(summary)

            print(f"{cls:14s} LOG_INCOMPLETE")
            continue

        duration = seconds_from_time(elapsed[-1])
        end = log.stat().st_mtime
        start = end - duration

        logged_auc = float(metric[-1])

        if logged_auc > 1:
            logged_auc /= 100

        selected = []
        duplicates = 0
        missing = 0

        for key, candidates in all_images.items():

            matches = [
                r for r in candidates
                if start <= r["mtime"] <= end
            ]

            if len(matches) == 1:
                selected.append(matches[0])

            elif len(matches) == 0:
                missing += 1

            else:
                duplicates += 1

        auc = None

        if len({r["label"] for r in selected}) == 2:

            auc = roc_auc_score(
                [r["label"] for r in selected],
                [r["score"] for r in selected]
            )

        complete = (
            expected > 0
            and len(selected) == expected
            and duplicates == 0
            and missing == 0
            and parse_errors == 0
        )

        metric_match = (
            auc is not None
            and abs(auc - logged_auc) <= 0.00051
        )

        if complete and metric_match:
            status = "CANDIDATE_MATCH"
            recovered.extend(selected)
        else:
            status = "NEEDS_CHECK"

        summary.update({
            "recovered_images": len(selected),
            "duplicate_images": duplicates,
            "missing_images": missing,
            "recovered_auroc": auc,
            "logged_auroc": logged_auc,
            "status": status,
        })

        summaries.append(summary)

        print(f"\n{cls:14s} {status}")
        print(f"  Coverage: {len(selected)}/{expected}")
        print(f"  Missing: {missing}")
        print(f"  Duplicates: {duplicates}")
        print(f"  Parse errors: {parse_errors}")
        print(f"  Recovered AUROC: {auc}")
        print(f"  Logged AUROC:    {logged_auc}")
        print("  Start:", datetime.fromtimestamp(start))
        print("  End:  ", datetime.fromtimestamp(end))


OUT.mkdir(parents=True, exist_ok=True)

summary_path = OUT / "recovery_summary.csv"

with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summaries[0])
    )
    writer.writeheader()
    writer.writerows(summaries)

manifest_path = OUT / "recovered_predictions.csv"

fields = [
    "version", "class", "defect_type",
    "image_id", "label", "score", "mtime", "path"
]

with manifest_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(recovered)

print("\n========== FINAL SUMMARY ==========")

for version in CONFIGS:

    results = [
        r for r in summaries
        if r["version"] == version
    ]

    passed = [
        r for r in results
        if r["status"] == "CANDIDATE_MATCH"
    ]

    total = sum(r["recovered_images"] for r in passed)

    print(f"\n{version}")
    print(f"Matched classes: {len(passed)}/10")
    print(f"Matched images:  {total}/1197")

    if len(passed) == 10:
        mean_auc = sum(
            r["recovered_auroc"] for r in passed
        ) / 10

        print(f"Mean I-AUROC: {mean_auc * 100:.4f}%")

print("\nSummary:", summary_path)
print("Manifest:", manifest_path)
