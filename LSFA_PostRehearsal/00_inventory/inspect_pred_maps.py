from pathlib import Path
from collections import Counter
from datetime import datetime
import csv

workspace = Path(__file__).resolve().parents[2]

output = (
    workspace
    / "LSFA_PostRehearsal"
    / "00_inventory"
)

output.mkdir(parents=True, exist_ok=True)

repos = ["LSFA", "LSFA_REPRO_R1"]
rows = []

for repo in repos:

    root = workspace / repo / "PatchCore" / "pred_maps"

    if not root.exists():
        print("Missing:", root)
        continue

    for p in sorted(root.rglob("*")):

        if not p.is_file():
            continue

        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        parts = p.relative_to(root).parts

        if len(parts) < 3:
            continue

        cls = parts[0]
        defect = parts[1]

        score_text, sep, original_name = p.stem.partition("_")

        score = None

        if sep:
            try:
                score = float(score_text)
            except ValueError:
                pass
        else:
            original_name = p.name

        rows.append({
            "repo": repo,
            "class": cls,
            "defect_type": defect,
            "is_anomaly": int(defect != "good"),
            "image_id": original_name,
            "anomaly_score": score,
            "modified_time": datetime.fromtimestamp(
                p.stat().st_mtime
            ).isoformat(timespec="seconds"),
            "path": p.relative_to(workspace).as_posix(),
        })

fields = [
    "repo",
    "class",
    "defect_type",
    "is_anomaly",
    "image_id",
    "anomaly_score",
    "modified_time",
    "path",
]

csv_path = output / "pred_maps_inventory.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\n===== IMAGE INVENTORY =====")

for repo in repos:

    subset = [r for r in rows if r["repo"] == repo]

    unique_images = {
        (r["class"], r["defect_type"], r["image_id"])
        for r in subset
    }

    print(f"\nRepository: {repo}")
    print("Total files:", len(subset))
    print("Unique image IDs:", len(unique_images))
    print("Repeated image IDs:", len(subset) - len(unique_images))
    print("Normal files:", sum(not r["is_anomaly"] for r in subset))
    print("Anomalous files:", sum(r["is_anomaly"] for r in subset))
    print("Parsed scores:", sum(r["anomaly_score"] is not None for r in subset))

    counts = Counter(r["class"] for r in subset)

    print("\nImages per class:")

    for cls, count in sorted(counts.items()):
        print(f"{cls:15s}: {count}")

    print("\nDefect types:")

    defects = Counter(
        (r["class"], r["defect_type"])
        for r in subset
    )

    for (cls, defect), count in sorted(defects.items()):
        print(f"{cls:15s} {defect:20s}: {count}")

print("\nCSV saved to:", csv_path)
print("Inventory completed.")
