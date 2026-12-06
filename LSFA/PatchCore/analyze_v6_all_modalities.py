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
    "dowel", "foam", "peach", "potato", "rope", "tire"
]

rows = []

for cls in classes:

    folder = root / cls / "epoch19"

    assert (folder / "SUCCESS").exists(), folder

    df = pd.read_csv(folder / "image_scores.csv")

    columns = [
        "xyz_score",
        "rgb_score",
        "fused_score"
    ]

    assert not df["sample_index"].duplicated().any()
    assert set(df["label"].unique()) == {0, 1}
    assert np.isfinite(df[columns].to_numpy()).all()

    y = df["label"].to_numpy()

    xyz = roc_auc_score(y, df["xyz_score"]) * 100
    rgb = roc_auc_score(y, df["rgb_score"]) * 100
    fused = roc_auc_score(y, df["fused_score"]) * 100

    best = max(xyz, rgb)
    modality = "XYZ" if xyz >= rgb else "RGB"
    gap = fused - best

    coef = pd.read_csv(folder / "fuser_coefficients.csv")

    detect = coef.loc[
        coef["fuser"] == "detect_fuser"
    ].iloc[0]

    wx = float(detect["xyz_effective"])
    wr = float(detect["rgb_effective"])

    reconstructed = (
        wx * df["xyz_score"]
        + wr * df["rgb_score"]
    )

    residual = df["fused_score"] - reconstructed

    reconstruction_error = np.max(
        np.abs(residual - residual.mean())
    )

    reconstruction_auc = (
        roc_auc_score(y, reconstructed) * 100
    )

    rows.append({
        "Category": cls,
        "Normal_Count": int((y == 0).sum()),
        "Anomaly_Count": int((y == 1).sum()),
        "XYZ_AUROC": xyz,
        "RGB_AUROC": rgb,
        "Fused_AUROC": fused,
        "Best_Single": best,
        "Best_Modality": modality,
        "Fusion_Gap_pp": gap,
        "XYZ_Coef": wx,
        "RGB_Coef": wr,
        "Reconstruction_Error": reconstruction_error,
        "Reconstruction_AUROC": reconstruction_auc
    })

result = pd.DataFrame(rows)

show = [
    "Category",
    "XYZ_AUROC",
    "RGB_AUROC",
    "Fused_AUROC",
    "Best_Modality",
    "Fusion_Gap_pp"
]

print("\n===== ALL CLASS MODALITY ANALYSIS =====")

print(
    result[show].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n===== MEAN AUROC =====")

for col in [
    "XYZ_AUROC",
    "RGB_AUROC",
    "Fused_AUROC",
    "Best_Single",
    "Fusion_Gap_pp"
]:
    print(f"{col}: {result[col].mean():.4f}")

print("\n===== FUSION ANALYSIS =====")

print(
    "Fusion beneficial:",
    int((result["Fusion_Gap_pp"] > 1e-8).sum()),
    "/ 10"
)

print(
    "Fusion harmful:",
    int((result["Fusion_Gap_pp"] < -1e-8).sum()),
    "/ 10"
)

print(
    "XYZ preferred:",
    int((result["Best_Modality"] == "XYZ").sum()),
    "/ 10"
)

print(
    "RGB preferred:",
    int((result["Best_Modality"] == "RGB").sum()),
    "/ 10"
)

result.to_csv(
    root / "all_modalities_summary.csv",
    index=False
)

figdir = root / "figures"
figdir.mkdir(exist_ok=True)

# Figure 1: Modality AUROC
ax = result.set_index("Category")[
    ["XYZ_AUROC", "RGB_AUROC", "Fused_AUROC"]
].plot(
    kind="bar",
    figsize=(15, 6)
)

ax.set_ylabel("I-AUROC (%)")
ax.set_ylim(0, 100)
ax.set_title("V6: Modality AUROC Comparison")
ax.legend(["XYZ-only", "RGB-only", "Fused"])
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    figdir / "all_modalities_auc.png",
    dpi=200
)

plt.close()

# Figure 2: Fusion gap
ax = result.set_index("Category")[
    "Fusion_Gap_pp"
].plot(
    kind="bar",
    figsize=(12, 5),
    color=[
        "seagreen" if x >= 0 else "indianred"
        for x in result["Fusion_Gap_pp"]
    ]
)

ax.axhline(0, color="black", linewidth=1)

ax.set_ylabel("Fusion Gap (pp)")
ax.set_title("Fused AUROC - Best Single Modality")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    figdir / "all_fusion_gap.png",
    dpi=200
)

plt.close()

print("\nALL RESULTS SAVED.")
