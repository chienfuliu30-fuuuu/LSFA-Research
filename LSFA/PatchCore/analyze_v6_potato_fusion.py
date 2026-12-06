from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(
    "experiments/v6_score_diagnostics/potato"
)

weights = [
    0, 0.01, 0.025, 0.05,
    0.1, 0.2, 0.3, 0.4378,
    0.5, 0.5903, 0.75, 1,
    2, 5, 10, 20, 50, 100
]

rows = []

plt.figure(figsize=(10, 5))

for epoch in [1, 19]:

    folder = root / f"epoch{epoch}"

    df = pd.read_csv(folder / "image_scores.csv")

    coef = pd.read_csv(
        folder / "fuser_coefficients.csv"
    )

    detect = coef.loc[
        coef["fuser"] == "detect_fuser"
    ].iloc[0]

    original_lambda = (
        detect["rgb_effective"]
        / detect["xyz_effective"]
    )

    y = df["label"].to_numpy()
    xyz = df["xyz_score"].to_numpy()
    rgb = df["rgb_score"].to_numpy()
    fused = df["fused_score"].to_numpy()

    original_auc = roc_auc_score(y, fused) * 100

    test_weights = sorted(
        set(weights + [original_lambda])
    )

    aucs = []

    print(f"\n===== Epoch {epoch} =====")

    print(
        f"Original Lambda: {original_lambda:.8f}"
    )

    print(f"Original AUC: {original_auc:.4f}%")

    print(
        "XYZ-only:",
        roc_auc_score(y, xyz) * 100
    )

    print(
        "RGB-only:",
        roc_auc_score(y, rgb) * 100
    )

    for weight in test_weights:

        score = xyz + weight * rgb

        auc = roc_auc_score(y, score) * 100

        aucs.append(auc)

        rows.append([
            epoch, weight, auc
        ])

        print(
            f"Lambda={weight:12.8f} "
            f"AUC={auc:.4f}%"
        )

    best_idx = int(np.argmax(aucs))

    print(
        "Exploratory Best Lambda:",
        test_weights[best_idx]
    )

    print(
        "Exploratory Best AUC:",
        aucs[best_idx]
    )

    plt.plot(
        test_weights,
        aucs,
        marker="o",
        label=f"Epoch {epoch}"
    )

    plt.scatter(
        original_lambda,
        original_auc,
        marker="*",
        s=180
    )

plt.xscale("symlog", linthresh=0.01)
plt.xlabel("RGB Weight Lambda")
plt.ylabel("I-AUROC (%)")
plt.title("Potato: Offline Fusion Weight Ablation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    root / "figures/fusion_weight_ablation.png",
    dpi=200
)

plt.close()

pd.DataFrame(
    rows,
    columns=["Epoch", "Lambda", "I-AUROC"]
).to_csv(
    root / "fusion_weight_ablation.csv",
    index=False
)

print("\nALL RESULTS SAVED.")
