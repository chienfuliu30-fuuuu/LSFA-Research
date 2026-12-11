from pathlib import Path
from sklearn.metrics import roc_auc_score
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "LSFA_PostRehearsal/00_inventory"

df = pd.read_csv(
    OUT / "v6_candidate_predictions.csv",
    dtype={"image_id": str}
)

selected_clusters = {
    "bagel": 11,
    "cable_gland": 11,
    "carrot": 11,
    "cookie": 11,
    "dowel": 11,
    "foam": 16,
    "peach": 11,
    "potato": 16,
    "rope": 11,
    "tire": 16,
}

expected_counts = {
    "bagel": 110,
    "cable_gland": 108,
    "carrot": 159,
    "cookie": 131,
    "dowel": 130,
    "foam": 100,
    "peach": 132,
    "potato": 114,
    "rope": 101,
    "tire": 112,
}

selected = []
aucs = []

for cls, cluster in selected_clusters.items():

    subset = df[
        (df["class"] == cls)
        & (df["cluster_id"] == cluster)
    ].copy()

    assert len(subset) == expected_counts[cls], cls

    assert not subset.duplicated(
        ["class", "defect_type", "image_id"]
    ).any(), cls

    assert subset["path"].map(
        lambda p: (ROOT / p).is_file()
    ).all(), cls

    auc = roc_auc_score(
        subset["label"],
        subset["score"]
    )

    aucs.append(auc)
    selected.append(subset)

    print(
        f"{cls:15s} | "
        f"Cluster {cluster:2d} | "
        f"Images {len(subset):3d} | "
        f"I-AUROC {auc * 100:.6f}%"
    )

result = pd.concat(selected, ignore_index=True)

assert len(result) == 1197

result["version"] = "V6_candidate"
result["verification_status"] = "PROVISIONAL"

path = OUT / "V6_provisional_predictions.csv"

result.to_csv(path, index=False)

print("\n===== V6 PROVISIONAL SUMMARY =====")
print("Total images:", len(result))
print("Total classes:", result["class"].nunique())
print(f"Mean I-AUROC: {sum(aucs)/len(aucs)*100:.6f}%")
print("Status: PROVISIONAL")
print("Saved:", path)
