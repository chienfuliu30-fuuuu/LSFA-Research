from pathlib import Path
from collections import Counter
from datetime import datetime
from sklearn.metrics import roc_auc_score
import csv
import math

ROOT = Path(__file__).resolve().parents[2]

PRED_ROOT = ROOT / "LSFA/PatchCore/pred_maps"
OUT = ROOT / "LSFA_PostRehearsal/00_inventory"

GAP_SECONDS = 120

TARGETS = {
    "bagel":       (110, 0.999),
    "cable_gland": (108, 0.957),
    "carrot":      (159, 0.890),
    "cookie":      (131, 0.988),
    "dowel":       (130, 0.945),
    "foam":        (100, 0.936),
    "peach":       (132, 0.955),
    "potato":      (114, 0.818),
    "rope":        (101, 0.937),
    "tire":        (112, 0.841),
}

summary = []
candidates = []

for cls, (expected, target_auc) in TARGETS.items():

    records = []

    for p in (PRED_ROOT / cls).glob("*/*"):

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
                continue

        except ValueError:
            continue

        records.append({
            "version": "V6_candidate",
            "class": cls,
            "defect_type": p.parent.name,
            "image_id": image_id,
            "label": int(p.parent.name != "good"),
            "score": score,
            "mtime": p.stat().st_mtime,
            "path": p.relative_to(ROOT).as_posix(),
        })

    records.sort(key=lambda r: r["mtime"])

    groups = []

    for r in records:

        if (
            not groups
            or r["mtime"] - groups[-1][-1]["mtime"]
               > GAP_SECONDS
        ):
            groups.append([])

        groups[-1].append(r)

    print(f"\n========== {cls} ==========")
    print("Expected images:", expected)
    print("Target AUROC:", target_auc)
    print("Timestamp clusters:", len(groups))

    dates = Counter(
        datetime.fromtimestamp(r["mtime"])
        .strftime("%Y-%m-%d")
        for r in records
    )

    print("Files by date:", dict(sorted(dates.items())))

    matched = 0

    for group_id, group in enumerate(groups):

        keys = {
            (r["defect_type"], r["image_id"])
            for r in group
        }

        unique_count = len(keys)
        duplicates = len(group) - unique_count

        auc = None

        if (
            unique_count == expected
            and duplicates == 0
            and len({r["label"] for r in group}) == 2
        ):
            auc = roc_auc_score(
                [r["label"] for r in group],
                [r["score"] for r in group]
            )

        start = datetime.fromtimestamp(group[0]["mtime"])
        end = datetime.fromtimestamp(group[-1]["mtime"])

        status = "NO_MATCH"

        if auc is not None:
            if abs(auc - target_auc) <= 0.00051:

                status = "CANDIDATE_MATCH"
                matched += 1

                for r in group:
                    candidates.append({
                        **r,
                        "cluster_id": group_id
                    })

            else:
                status = "COMPLETE_OTHER_RUN"

        auc_text = (
            f"{auc * 100:.4f}%"
            if auc is not None else "N/A"
        )

        print(
            f"Cluster {group_id:02d} | "
            f"{start:%m-%d %H:%M:%S} -> "
            f"{end:%m-%d %H:%M:%S} | "
            f"Files={len(group):3d} | "
            f"Unique={unique_count:3d}/{expected} | "
            f"Duplicates={duplicates:3d} | "
            f"AUC={auc_text} | {status}"
        )

        summary.append({
            "class": cls,
            "cluster_id": group_id,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "files": len(group),
            "unique_images": unique_count,
            "expected_images": expected,
            "duplicates": duplicates,
            "auroc": auc,
            "target_auroc": target_auc,
            "status": status,
        })

    print("Matched clusters:", matched)

# Save cluster summary
with (OUT / "v6_cluster_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)

# Save all candidate predictions
fields = [
    "version", "class", "defect_type",
    "image_id", "label", "score",
    "mtime", "path", "cluster_id"
]

with (OUT / "v6_candidate_predictions.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(candidates)

print("\n========== FINAL SUMMARY ==========")

matched_classes = 0

for cls in TARGETS:

    count = sum(
        r["class"] == cls
        and r["status"] == "CANDIDATE_MATCH"
        for r in summary
    )

    if count == 1:
        status = "UNIQUE_CANDIDATE"
        matched_classes += 1
    elif count > 1:
        status = "MULTIPLE_CANDIDATES"
    else:
        status = "NOT_FOUND"

    print(f"{cls:14s}: {count} | {status}")

print(f"\nUnique candidate classes: {matched_classes}/10")
print("Candidate image rows:", len(candidates))

print("\nSaved:")
print(OUT / "v6_cluster_summary.csv")
print(OUT / "v6_candidate_predictions.csv")
