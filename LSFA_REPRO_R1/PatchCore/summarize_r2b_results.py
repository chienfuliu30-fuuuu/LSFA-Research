from pathlib import Path
import re
import pandas as pd

ROOT = Path(
    "experiments/r2b_accum_evaluation/20261204_164132"
)

classes = [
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

paper_i = [
    100.0, 93.9, 98.2, 98.9, 96.1,
    95.1, 98.3, 96.2, 98.9, 95.1
]

paper_a = [
    98.6, 97.4, 98.1, 94.6, 92.5,
    94.1, 98.3, 98.3, 97.4, 98.3
]

pattern = re.compile(
    r"Image ROCAUC:\s*([\d.]+).*?"
    r"Pixel ROCAUC:\s*([\d.]+).*?"
    r"AU-PRO:\s*([\d.]+)"
)

rows = []

for idx, cls in enumerate(classes):

    folder = ROOT / cls

    assert (folder / "SUCCESS").is_file(), (
        f"Incomplete evaluation: {cls}"
    )

    text = (folder / "metrics.txt").read_text()

    match = pattern.search(text)

    assert match is not None, (
        f"Cannot parse metrics: {cls}"
    )

    i, p, a = [
        float(v) * 100 for v in match.groups()
    ]

    rows.append({
        "Category": cls,
        "I-AUROC": i,
        "P-AUROC": p,
        "AUPRO": a,
        "Paper_I-AUROC": paper_i[idx],
        "Paper_AUPRO": paper_a[idx],
        "I_Delta_pp": i - paper_i[idx],
        "A_Delta_pp": a - paper_a[idx]
    })

df = pd.DataFrame(rows)

mean_row = df.mean(numeric_only=True).to_dict()
mean_row["Category"] = "Mean"

df = pd.concat(
    [df, pd.DataFrame([mean_row])],
    ignore_index=True
)

df = df.round(4)

print("\n===== R2-B ALL CLASS RESULTS =====")
print(df.to_string(index=False))

df.to_csv(
    ROOT / "all_classes_metrics.csv",
    index=False
)

print("\n===== MEAN RESULTS =====")

mean = df.iloc[-1]

for key in [
    "I-AUROC",
    "P-AUROC",
    "AUPRO",
    "I_Delta_pp",
    "A_Delta_pp"
]:
    print(f"{key}: {mean[key]:.4f}")

print("\nR2-B RESULT SUMMARY SUCCESS")


# Load previous experiments.

r1 = pd.read_csv(
    "experiments/r1_evaluation/20261203_205056/"
    "all_classes_metrics.csv"
)

r2a_run = Path(
    "../Adaptation/experiments/r2_accum/latest_run.txt"
).read_text().strip()

r2a = pd.read_csv(
    Path("experiments/r2_accum_evaluation")
    / Path(r2a_run).name
    / "all_classes_metrics.csv"
)

metrics = ["I-AUROC", "P-AUROC", "AUPRO"]

compare = df[["Category"] + metrics].copy()

compare = compare.rename(
    columns={m: m + "_R2B" for m in metrics}
)

for name, table in [
    ("R1", r1),
    ("R2A", r2a)
]:

    table = table[["Category"] + metrics].rename(
        columns={m: m + "_" + name for m in metrics}
    )

    compare = compare.merge(
        table,
        on="Category",
        validate="one_to_one"
    )

assert len(compare) == 11

for metric in metrics:

    compare[metric + "_Gain_vs_R1"] = (
        compare[metric + "_R2B"]
        - compare[metric + "_R1"]
    )

    compare[metric + "_Gain_vs_R2A"] = (
        compare[metric + "_R2B"]
        - compare[metric + "_R2A"]
    )

print()
print("===== R2-B VS R2-A VS R1 =====")

for metric in metrics:

    columns = [
        "Category",
        metric + "_R1",
        metric + "_R2A",
        metric + "_R2B",
        metric + "_Gain_vs_R1",
        metric + "_Gain_vs_R2A"
    ]

    print()
    print(metric)

    print(
        compare[columns].round(4).to_string(index=False)
    )

compare.round(4).to_csv(
    ROOT / "r2b_vs_r2a_vs_r1.csv",
    index=False
)

print("R2-B COMPARISON SUCCESS")
