from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("experiments/v6_score_diagnostics")

classes = [
    "bagel", "cable_gland", "carrot", "cookie",
    "dowel", "foam", "peach", "potato",
    "rope", "tire"
]

weights = [
    0, 0.001, 0.005, 0.01,
    0.025, 0.05, 0.1, 0.2,
    0.3, 0.5, 0.75, 1,
    2, 5, 10, 20, 50, 100,
    np.inf
]

frames = {}
baseline = {}
rows = []

for cls in classes:

    folder = root / cls / "epoch19"

    assert (folder / "SUCCESS").exists()

    df = pd.read_csv(folder / "image_scores.csv")

    columns = [
        "xyz_score", "rgb_score", "fused_score"
    ]

    assert not df["sample_index"].duplicated().any()
    assert set(df["label"].unique()) == {0, 1}
    assert np.isfinite(df[columns].to_numpy()).all()

    frames[cls] = df

    baseline[cls] = roc_auc_score(
        df["label"], df["fused_score"]
    ) * 100

for weight in weights:

    for cls in classes:

        df = frames[cls]

        xyz = df["xyz_score"].to_numpy()
        rgb = df["rgb_score"].to_numpy()

        if np.isinf(weight):
            score = rgb
        else:
            score = xyz + weight * rgb

        auc = roc_auc_score(
            df["label"], score
        ) * 100

        rows.append({
            "Category": cls,
            "Lambda": weight,
            "I-AUROC": auc,
            "Original_Fused": baseline[cls],
            "Delta_pp": auc - baseline[cls]
        })

result = pd.DataFrame(rows)

table = result.pivot(
    index="Lambda",
    columns="Category",
    values="I-AUROC"
)

table = table.reindex(columns=classes)

table["Mean"] = table.mean(axis=1)

baseline_mean = np.mean(list(baseline.values()))

table["Delta_pp"] = table["Mean"] - baseline_mean

print("\n===== ORIGINAL FUSION =====")
print(f"Mean I-AUROC: {baseline_mean:.4f}%")

print("\n===== COMMON WEIGHT SWEEP =====")
print(table.round(4).to_string())

best_weight = table["Mean"].idxmax()

best_auc = table.loc[best_weight, "Mean"]

print("\n===== EXPLORATORY BEST =====")
print("Common Lambda:", best_weight)
print(f"Mean I-AUROC: {best_auc:.4f}%")
print(f"Improvement: {best_auc-baseline_mean:+.4f} pp")

print("\n===== PER-CLASS COMPARISON =====")

comparison = pd.DataFrame({
    "Original": pd.Series(baseline),
    "Common_Weight": table.loc[best_weight, classes]
})

comparison["Delta_pp"] = (
    comparison["Common_Weight"]
    - comparison["Original"]
)

print(comparison.round(4).to_string())

# Oracle: best of XYZ, RGB and original fusion.
oracle_rows = []

for cls in classes:

    df = frames[cls]

    xyz = roc_auc_score(
        df["label"], df["xyz_score"]
    ) * 100

    rgb = roc_auc_score(
        df["label"], df["rgb_score"]
    ) * 100

    fused = baseline[cls]

    oracle_rows.append(max(xyz, rgb, fused))

print("\n===== ORACLE DIAGNOSTIC =====")
print(f"Oracle Mean: {np.mean(oracle_rows):.4f}%")

result.to_csv(
    root / "common_fusion_all_classes.csv",
    index=False
)

table.to_csv(
    root / "common_fusion_summary.csv"
)

comparison.to_csv(
    root / "common_fusion_comparison.csv"
)

figdir = root / "figures"
figdir.mkdir(exist_ok=True)

# Plot finite weights only.
finite = table[np.isfinite(table.index)]

plt.figure(figsize=(11, 5))

plt.plot(
    finite.index,
    finite["Mean"],
    marker="o",
    label="Common RGB Weight"
)

plt.axhline(
    baseline_mean,
    linestyle="--",
    label="Original V6 Fusion"
)

plt.axhline(
    np.mean(oracle_rows),
    linestyle=":",
    label="Oracle Diagnostic"
)

plt.axhline(
    97.1,
    linestyle="--",
    label="Original Paper"
)

plt.xscale("symlog", linthresh=0.001)
plt.xlabel("Common RGB Weight Lambda")
plt.ylabel("Mean I-AUROC (%)")
plt.title("V6: Common Fusion Weight Ablation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    figdir / "common_fusion_weight.png",
    dpi=200
)

plt.close()

print("\nALL RESULTS SAVED.")
