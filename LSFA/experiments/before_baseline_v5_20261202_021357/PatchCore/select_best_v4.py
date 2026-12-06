import re
import csv
import math
import shutil
import json
from pathlib import Path

ROOT = Path("experiments/baseline_v4_all_epochs")

WEIGHTS = Path("../Adaptation/savemodelnew")

CLASSES = [
    "bagel", "cable_gland", "carrot", "cookie",
    "dowel", "foam", "peach", "potato",
    "rope", "tire"
]

EPOCHS = range(4)

PATTERN = re.compile(
    r"Image ROCAUC:\s*([\d.]+).*?"
    r"Pixel ROCAUC:\s*([\d.]+).*?"
    r"AU-PRO:\s*([\d.]+)"
)

summary = []
all_rows = []

for epoch in EPOCHS:

    epoch_root = ROOT / f"epoch{epoch}"
    rows = []

    for cls in CLASSES:

        folder = epoch_root / cls

        assert (folder / "SUCCESS").exists(), (
            f"Incomplete evaluation: epoch{epoch}/{cls}"
        )

        text = (folder / "metrics.txt").read_text()

        matches = PATTERN.findall(text)

        assert len(matches) == 1, (
            epoch, cls, matches
        )

        values = list(map(float, matches[0]))

        assert all(
            math.isfinite(v) and 0 <= v <= 1
            for v in values
        ), (epoch, cls, values)

        i, p, a = [v * 100 for v in values]

        rows.append([cls, i, p, a])
        all_rows.append([epoch, cls, i, p, a])

    mean_i = sum(r[1] for r in rows) / len(rows)
    mean_p = sum(r[2] for r in rows) / len(rows)
    mean_a = sum(r[3] for r in rows) / len(rows)

    composite = (
        0.5 * mean_i
        + 0.2 * mean_p
        + 0.3 * mean_a
    )

    summary.append({
        "epoch": epoch,
        "I-AUROC": mean_i,
        "P-AUROC": mean_p,
        "AUPRO": mean_a,
        "Composite": composite
    })

    with (epoch_root / "all_classes_metrics.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Category", "I-AUROC",
            "P-AUROC", "AUPRO"
        ])

        writer.writerows(rows)

        writer.writerow([
            "Mean", mean_i, mean_p, mean_a
        ])

# Ranking priority:
# 1. I-AUROC
# 2. AUPRO
# 3. P-AUROC
# 4. Earlier epoch if all scores are tied

ranking = sorted(
    summary,
    key=lambda r: (
        round(r["I-AUROC"], 6),
        round(r["AUPRO"], 6),
        round(r["P-AUROC"], 6),
        -r["epoch"]
    ),
    reverse=True
)

best = ranking[0]
last = summary[-1]

# Save epoch summary
with (ROOT / "epoch_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "epoch", "I-AUROC", "P-AUROC",
            "AUPRO", "Composite"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)

# Save all category results
with (ROOT / "all_epochs_all_classes.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Epoch", "Category", "I-AUROC",
        "P-AUROC", "AUPRO"
    ])

    writer.writerows(all_rows)

# Save representative checkpoints
best_src = WEIGHTS / (
    f"epoch{best['epoch']}_baseline_v4.pkl"
)

last_src = WEIGHTS / (
    f"epoch{last['epoch']}_baseline_v4.pkl"
)

shutil.copy2(
    best_src,
    ROOT / "best_checkpoint.pkl"
)

shutil.copy2(
    last_src,
    ROOT / "last_checkpoint.pkl"
)

# Record selection criteria and results
selection = {
    "selection_type": "exploratory_test_set_selection",
    "ranking_priority": [
        "I-AUROC", "AUPRO", "P-AUROC",
        "earlier_epoch"
    ],
    "best": best,
    "last": last,
    "best_source": str(best_src),
    "last_source": str(last_src)
}

(ROOT / "checkpoint_selection.json").write_text(
    json.dumps(selection, indent=4)
)

# Print results
print("\n===== BASELINE V4 CHECKPOINT RANKING =====\n")

print(
    f"{'Rank':<6}"
    f"{'Epoch':<8}"
    f"{'I-AUROC':>12}"
    f"{'P-AUROC':>12}"
    f"{'AUPRO':>12}"
    f"{'Composite':>12}"
)

for rank, row in enumerate(ranking, 1):

    print(
        f"{rank:<6}"
        f"{row['epoch']:<8}"
        f"{row['I-AUROC']:12.2f}"
        f"{row['P-AUROC']:12.2f}"
        f"{row['AUPRO']:12.2f}"
        f"{row['Composite']:12.3f}"
    )

print("\nBest Epoch:", best["epoch"])
print("Best I-AUROC:", f"{best['I-AUROC']:.2f}%")
print("Best P-AUROC:", f"{best['P-AUROC']:.2f}%")
print("Best AUPRO:", f"{best['AUPRO']:.2f}%")

print("\nLast Epoch:", last["epoch"])

print("\n===== Best vs Last =====")

for key in ["I-AUROC", "P-AUROC", "AUPRO"]:

    delta = best[key] - last[key]

    print(f"{key}: {delta:+.2f} pp")

print("\nBest checkpoint selection: SUCCESS")
