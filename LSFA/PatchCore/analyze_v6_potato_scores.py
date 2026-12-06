from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(
    "experiments/v6_score_diagnostics/potato"
)

figdir = root / "figures"
figdir.mkdir(exist_ok=True)

columns = [
    "xyz_max",
    "rgb_max",
    "xyz_score",
    "rgb_score",
    "fused_score"
]

epochs = [1, 19]

results = []
statistics = []
frames = {}
coefficients = {}

for epoch in epochs:

    folder = root / f"epoch{epoch}"

    df = pd.read_csv(folder / "image_scores.csv")

    assert not df["sample_index"].duplicated().any()
    assert set(df["label"].unique()) == {0, 1}
    assert np.isfinite(df[columns].to_numpy()).all()

    frames[epoch] = df

    coef = pd.read_csv(
        folder / "fuser_coefficients.csv"
    )

    detect = coef.loc[
        coef["fuser"] == "detect_fuser"
    ].iloc[0]

    coefficients[epoch] = (
        float(detect["xyz_effective"]),
        float(detect["rgb_effective"])
    )

    y = df["label"].to_numpy()

    print(f"\n===== Epoch {epoch} =====")
    print("Normal samples:", (y == 0).sum())
    print("Anomaly samples:", (y == 1).sum())

    for col in columns:

        score = df[col].to_numpy()

        auc = roc_auc_score(y, score)

        normal = score[y == 0]
        abnormal = score[y == 1]

        normal_mean = normal.mean()
        anomaly_mean = abnormal.mean()

        pooled_std = np.sqrt(
            (normal.var() + abnormal.var()) / 2
        )

        separation = (
            (anomaly_mean - normal_mean)
            / max(pooled_std, 1e-12)
        )

        print(
            f"{col:15s} "
            f"AUROC={auc*100:.4f}%  "
            f"NormalMean={normal_mean:.6f}  "
            f"AnomalyMean={anomaly_mean:.6f}  "
            f"Separation={separation:.6f}"
        )

        results.append([
            epoch, col, auc * 100
        ])

        statistics.append([
            epoch, col,
            normal_mean, normal.std(),
            anomaly_mean, abnormal.std(),
            separation
        ])

    # Check linear fuser reconstruction.
    wx, wr = coefficients[epoch]

    linear = (
        wx * df["xyz_score"].to_numpy()
        + wr * df["rgb_score"].to_numpy()
    )

    residual = (
        df["fused_score"].to_numpy() - linear
    )

    intercept = residual.mean()
    error = np.max(np.abs(residual - intercept))

    print("Fuser intercept:", intercept)
    print("Reconstruction max error:", error)
    print(
        "Reconstructed AUROC:",
        roc_auc_score(y, linear) * 100
    )

# Export numerical results.
auc_df = pd.DataFrame(
    results,
    columns=["Epoch", "Score", "AUROC"]
)

auc_df.to_csv(
    root / "modality_auc.csv",
    index=False
)

stat_df = pd.DataFrame(
    statistics,
    columns=[
        "Epoch", "Score",
        "Normal_Mean", "Normal_STD",
        "Anomaly_Mean", "Anomaly_STD",
        "Separation"
    ]
)

stat_df.to_csv(
    root / "score_statistics.csv",
    index=False
)

print("\n===== AUROC COMPARISON =====")

table = auc_df.pivot(
    index="Score",
    columns="Epoch",
    values="AUROC"
)

table["Delta_pp"] = table[19] - table[1]

print(table.round(4).to_string())

# AUROC comparison chart.
ax = table[[1, 19]].plot(
    kind="bar",
    figsize=(10, 5),
    rot=0
)

ax.set_ylabel("AUROC (%)")
ax.set_title("Potato: Modality AUROC")
ax.set_ylim(0, 100)
ax.legend(["Epoch 1", "Epoch 19"])
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    figdir / "modality_auc.png",
    dpi=200
)
plt.close()

# Score distributions: raw and standardized.
for col in columns:

    for standardized in [False, True]:

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4.5)
        )

        for ax, epoch in zip(axes, epochs):

            df = frames[epoch]
            y = df["label"].to_numpy()
            s = df[col].to_numpy()

            if standardized:

                normal = s[y == 0]

                s = (
                    (s - normal.mean())
                    / max(normal.std(), 1e-12)
                )

            bins = np.histogram_bin_edges(
                s, bins=20
            )

            for label, name in [
                (0, "Normal"),
                (1, "Anomaly")
            ]:

                ax.hist(
                    s[y == label],
                    bins=bins,
                    density=True,
                    alpha=0.55,
                    label=name
                )

            auc = roc_auc_score(y, s)

            ax.set_title(
                f"Epoch {epoch}, "
                f"AUROC={auc*100:.2f}%"
            )

            ax.set_xlabel(
                "Standardized score"
                if standardized
                else "Anomaly score"
            )

            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(alpha=0.2)

        suffix = (
            "standardized"
            if standardized
            else "raw"
        )

        fig.suptitle(f"{col}: {suffix}")

        fig.tight_layout()

        fig.savefig(
            figdir / f"{col}_{suffix}.png",
            dpi=200
        )

        plt.close(fig)

# ROC curve comparison.
for col in columns:

    plt.figure(figsize=(6, 5))

    for epoch in epochs:

        df = frames[epoch]

        fpr, tpr, _ = roc_curve(
            df["label"], df[col]
        )

        auc = roc_auc_score(
            df["label"], df[col]
        )

        plt.plot(
            fpr, tpr,
            label=f"Epoch {epoch}: {auc:.4f}"
        )

    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Potato ROC: {col}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figdir / f"{col}_roc.png",
        dpi=200
    )

    plt.close()

print("\nALL ANALYSIS SAVED.")
