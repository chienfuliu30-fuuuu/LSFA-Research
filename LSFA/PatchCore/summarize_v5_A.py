from pathlib import Path
import re
import math
import csv

ROOT = Path(
    "experiments/baseline_v5_A_evaluation"
)

CLASSES = [
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire"
]

rows = []

for cls in CLASSES:

    folder = ROOT / cls

    assert (folder / "SUCCESS").exists(), (
        f"Incomplete evaluation: {cls}"
    )

    path = folder / "metrics.txt"

    text = path.read_text()

    patterns = [
        r"Image\s+ROCAUC:\s*([0-9.eE+-]+)",
        r"Pixel\s+ROCAUC:\s*([0-9.eE+-]+)",
        r"AU[-\s]?PRO:\s*([0-9.eE+-]+)"
    ]

    values = []

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match is None:
            raise ValueError(
                f"Cannot parse {cls}: {text}"
            )

        value = float(match.group(1))

        assert math.isfinite(value)
        assert 0 <= value <= 1

        values.append(value * 100)

    rows.append([cls] + values)

mean = [
    sum(row[i] for row in rows) / len(rows)
    for i in range(1, 4)
]

header = [
    "Category",
    "I-AUROC (%)",
    "P-AUROC (%)",
    "AUPRO (%)"
]

out = ROOT / "all_classes_metrics.csv"

with out.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(header)

    for row in rows:

        writer.writerow(
            [row[0]] +
            [f"{v:.4f}" for v in row[1:]]
        )

    writer.writerow(
        ["Mean"] +
        [f"{v:.4f}" for v in mean]
    )

print(
    f"{'Category':16s}"
    f"{'I-AUROC':>12s}"
    f"{'P-AUROC':>12s}"
    f"{'AUPRO':>12s}"
)

for row in rows:

    print(
        f"{row[0]:16s}"
        f"{row[1]:12.2f}"
        f"{row[2]:12.2f}"
        f"{row[3]:12.2f}"
    )

print("-" * 52)

print(
    f"{'Mean':16s}"
    f"{mean[0]:12.2f}"
    f"{mean[1]:12.2f}"
    f"{mean[2]:12.2f}"
)

print("\nSaved:", out)
