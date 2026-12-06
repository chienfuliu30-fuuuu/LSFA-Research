import re
import pandas as pd
from pathlib import Path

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

rows = []

for cls in classes:

    if cls == "bagel":
        log = Path("logs/bagel_reproduction_retry.log")
    else:
        log = Path(f"logs/{cls}_reproduction.log")

        success = Path(
            f"experiments/paper_reproduction/{cls}/SUCCESS"
        )
        assert success.exists(), f"Incomplete class: {cls}"

    assert log.exists(), f"Missing log: {log}"

    text = log.read_text()

    pattern = (
        rf"Class: {re.escape(cls)},[^\r\n]*?"
        r"Image ROCAUC:\s*([\d.]+),[^\r\n]*?"
        r"Pixel ROCAUC:\s*([\d.]+),[^\r\n]*?"
        r"AU-PRO:\s*([\d.]+)"
    )

    matches = re.findall(pattern, text)

    assert len(matches) == 1, (
        f"Expected one metric record for {cls}, "
        f"found {len(matches)}"
    )

    i_auc, p_auc, aupro = map(float, matches[0])

    assert all(
        0 <= v <= 1 for v in [i_auc, p_auc, aupro]
    ), f"Invalid metrics: {cls}"

    rows.append({
        "Category": cls,
        "I-AUROC": i_auc * 100,
        "P-AUROC": p_auc * 100,
        "AUPRO": aupro * 100
    })

df = pd.DataFrame(rows)

metrics = ["I-AUROC", "P-AUROC", "AUPRO"]

mean_row = {"Category": "Mean"}

for metric in metrics:
    mean_row[metric] = df[metric].mean()

df = pd.concat(
    [df, pd.DataFrame([mean_row])],
    ignore_index=True
)

output = Path("experiments/paper_reproduction")
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "all_classes_metrics.csv",
    index=False,
    float_format="%.2f"
)

markdown = df.to_markdown(
    index=False,
    floatfmt=".2f"
)

(output / "all_classes_metrics.md").write_text(
    markdown + "\n"
)

print("\n===== LSFA REPRODUCTION RESULTS (%) =====\n")
print(markdown)

print("\nCompleted classes:", len(rows))
print("Results saved to:", output)
print("Summary: SUCCESS")
