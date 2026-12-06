from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("experiments/v6_calibration")

classes = [
    "bagel", "cable_gland", "carrot",
    "cookie", "dowel", "foam", "peach",
    "potato", "rope", "tire"
]

paper = [
    100.0, 93.9, 98.2, 98.9, 96.1,
    95.1, 98.3, 96.2, 98.9, 95.1
]

rows = []

for cls in classes:

    folder = root / cls

    assert (folder / "SUCCESS").exists(), cls

    df = pd.read_csv(folder / "metrics.csv")

    assert len(df) == 1
    assert df.iloc[0]["Category"] == cls

    rows.append(df)

result = pd.concat(rows, ignore_index=True)

result["Paper"] = paper

for name in ["F0", "F2", "F3"]:

    assert np.isfinite(result[name]).all()

    result[f"{name}_Paper_Gap"] = (
        result[name] - result["Paper"]
    )

result.to_csv(
    root / "all_classes_metrics.csv",
    index=False
)

columns = [
    "Category",
    "F0", "F2", "F3", "Paper",
    "F2_Lambda", "F3_Lambda",
    "F2_Delta_pp", "F3_Delta_pp"
]

print("\n===== ALL CLASS RESULTS =====")

print(
    result[columns].round(4).to_string(index=False)
)

print("\n===== MEAN I-AUROC =====")

for name in ["F0", "XYZ", "RGB", "F2", "F3", "Paper"]:

    print(
        f"{name}: {result[name].mean():.4f}%"
    )

print("\n===== IMPROVEMENT =====")

for name in ["F2", "F3"]:

    delta = result[name] - result["F0"]

    print(
        f"{name} Mean Improvement: "
        f"{delta.mean():+.4f} pp"
    )

    print(
        f"{name} Improved Classes: "
        f"{(delta > 1e-8).sum()}/10"
    )

    print(
        f"{name} Declined Classes: "
        f"{(delta < -1e-8).sum()}/10"
    )

print("\n===== REPRODUCTION CHECK =====")

if "F0_Reproduction_Delta_pp" in result.columns:

    delta = result["F0_Reproduction_Delta_pp"]

    print(
        "Maximum absolute F0 difference:",
        delta.abs().max()
    )

print(
    "Total Validation Samples:",
    result["Validation_Count"].sum()
)

print(
    "Total Test Samples:",
    result["Test_Count"].sum()
)

figdir = root / "figures"
figdir.mkdir(exist_ok=True)

# Figure 1: AUROC comparison
ax = result.set_index("Category")[
    ["F0", "F2", "F3", "Paper"]
].plot(
    kind="bar",
    figsize=(15, 6)
)

ax.set_ylabel("I-AUROC (%)")
ax.set_ylim(0, 105)
ax.set_title("V6 Score Calibration Comparison")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    figdir / "calibration_comparison.png",
    dpi=200
)
plt.close()

# Figure 2: AUROC improvement
ax = result.set_index("Category")[
    ["F2_Delta_pp", "F3_Delta_pp"]
].plot(
    kind="bar",
    figsize=(12, 5)
)

ax.axhline(0, color="black")
ax.set_ylabel("Improvement (pp)")
ax.set_title("Calibration Improvement over F0")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    figdir / "calibration_improvement.png",
    dpi=200
)
plt.close()

# Figure 3: Effective RGB weights
ax = result.set_index("Category")[
    ["F2_Lambda", "F3_Lambda"]
].plot(
    kind="bar",
    figsize=(12, 5)
)

ax.set_ylabel("Effective RGB Weight")
ax.set_title("Validation-based Modality Weights")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    figdir / "calibration_weights.png",
    dpi=200
)
plt.close()

print("\nALL RESULTS SAVED.")
