from pathlib import Path
import re
import csv
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

root = Path("experiments/v6_epoch_analysis")

classes = ["potato", "tire", "foam"]
epochs = [0, 1, 4, 9, 14, 19]

patterns = [
    r"Image ROCAUC\s*:\s*([0-9.]+)",
    r"Pixel ROCAUC\s*:\s*([0-9.]+)",
    r"AU[-\s]?PRO\s*:\s*([0-9.]+)"
]

metrics = ["I-AUROC", "P-AUROC", "AUPRO"]

v5 = {
    "potato": [92.2, 99.6, 97.4],
    "tire": [86.8, 99.6, 97.3],
    "foam": [92.7, 98.9, 94.6]
}

rows = []

figdir = root / "figures"
figdir.mkdir(exist_ok=True)

for cls in classes:

    values = []

    for epoch in epochs:

        folder = root / cls / f"epoch{epoch}"

        assert (folder / "SUCCESS").exists(), folder

        text = (folder / "metrics.txt").read_text()

        scores = []

        for pattern in patterns:

            match = re.search(
                pattern, text, re.IGNORECASE
            )

            if not match:
                raise RuntimeError(text)

            value = float(match.group(1))

            assert 0 <= value <= 1

            scores.append(value * 100)

        values.append(scores)
        rows.append([cls, epoch, epoch + 1, *scores])

    print(f"\n===== {cls.upper()} =====")

    print(
        f"{'Epochs':>8} "
        f"{'I-AUROC':>10} "
        f"{'P-AUROC':>10} "
        f"{'AUPRO':>10}"
    )

    for epoch, scores in zip(epochs, values):

        print(
            f"{epoch+1:>8} "
            f"{scores[0]:>10.2f} "
            f"{scores[1]:>10.2f} "
            f"{scores[2]:>10.2f}"
        )

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 4.5)
    )

    x = [e + 1 for e in epochs]

    for j, metric in enumerate(metrics):

        y = [v[j] for v in values]

        axes[j].plot(
            x, y,
            marker="o",
            linewidth=2,
            label="V6 B2"
        )

        axes[j].axhline(
            v5[cls][j],
            linestyle="--",
            label="V5-A"
        )

        for xx, yy in zip(x, y):
            axes[j].annotate(
                f"{yy:.1f}",
                (xx, yy),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center"
            )

        axes[j].set_title(metric)
        axes[j].set_xlabel("Completed Epochs")
        axes[j].set_ylabel("Score (%)")
        axes[j].set_xticks(x)
        axes[j].margins(y=0.2)
        axes[j].grid(alpha=0.3)
        axes[j].legend()

    fig.suptitle(f"V6 Epoch Analysis: {cls}")

    fig.tight_layout()

    fig.savefig(
        figdir / f"{cls}_epoch_accuracy.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

with (root / "epoch_accuracy.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Category",
        "Checkpoint_Epoch",
        "Completed_Epochs",
        *metrics
    ])

    writer.writerows(rows)

print("\nALL RESULTS SAVED.")
