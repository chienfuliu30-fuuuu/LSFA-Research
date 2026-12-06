from pathlib import Path
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path("experiments/v6_convergence")
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "bagel", "cable_gland", "carrot",
    "cookie", "dowel", "foam", "peach",
    "potato", "rope", "tire"
]

TAGS = {
    "train/total_loss": "Total Loss",
    "train/local_loss": "CLC Loss",
    "train/rotation_loss": "Rotation Loss",
    "train/memory_loss": "IFC Loss",
    "train/global_loss": "Global Loss",
    "train/learning_rate": "Learning Rate",
    "system/gpu_peak_mib": "GPU Peak Memory",
    "train/memory_active_samples": "IFC Active Samples",
    "epoch/average_loss": "Epoch Average Loss"
}

records = {}

for cls in CLASSES:

    log_dir = (
        ROOT / cls / "tensorboard_path.txt"
    ).read_text().strip()

    ea = EventAccumulator(
        log_dir,
        size_guidance={"scalars": 0}
    )
    ea.Reload()

    records[cls] = {}

    cls_out = OUT / cls
    cls_out.mkdir(exist_ok=True)

    with (cls_out / "scalars.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["Tag", "Step", "Value"])

        for tag in TAGS:

            if tag not in ea.Tags()["scalars"]:
                continue

            events = ea.Scalars(tag)

            x = np.array([e.step for e in events])
            y = np.array([e.value for e in events])

            records[cls][tag] = (x, y)

            for step, value in zip(x, y):
                writer.writerow([tag, step, value])

            plt.figure(figsize=(9, 5))

            plt.plot(
                x, y,
                alpha=0.65,
                label="Raw"
            )

            window = 5

            if len(y) >= window:
                smooth = np.convolve(
                    y,
                    np.ones(window) / window,
                    mode="valid"
                )

                plt.plot(
                    x[window-1:],
                    smooth,
                    linewidth=2,
                    label="Moving Average (5)"
                )

            plt.title(f"{cls} - {TAGS[tag]}")
            plt.xlabel("Logged Step")
            plt.ylabel(TAGS[tag])
            plt.grid(alpha=0.25)
            plt.legend()
            plt.tight_layout()

            name = tag.replace("/", "_")

            plt.savefig(
                cls_out / f"{name}.png",
                dpi=200
            )

            plt.close()

# Compare the same loss across all categories
for tag, title in TAGS.items():

    plt.figure(figsize=(11, 6))

    for cls in CLASSES:

        if tag not in records[cls]:
            continue

        x, y = records[cls][tag]

        plt.plot(x, y, label=cls)

    plt.title(f"V5-A - {title}")
    plt.xlabel("Logged Step")
    plt.ylabel(title)
    plt.grid(alpha=0.25)
    plt.legend(ncol=2)
    plt.tight_layout()

    plt.savefig(
        OUT / f"all_{tag.replace('/', '_')}.png",
        dpi=200
    )

    plt.close()

print("All convergence curves saved:")
print(OUT.resolve())
