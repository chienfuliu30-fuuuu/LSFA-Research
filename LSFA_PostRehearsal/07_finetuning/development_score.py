"""Normal-only development criterion; no test predictions or labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
sys.path.insert(0, str(WORK / "LSFA/PatchCore"))
from score_calibration import ModalityScoreFusion

CATEGORIES = json.loads((ROOT/"configuration.json").read_text())["development_categories"]


def score(data):
    if set(data.label) != {0} or data.sample_id.duplicated().any():
        raise ValueError("Expected unique normal validation samples")
    data = data.sort_values("sample_id")
    fit, held = data.iloc[::2], data.iloc[1::2]
    if len(held) < 2:
        raise ValueError("Insufficient held-out normals")
    fusion = ModalityScoreFusion(method="zscore", alpha=.5).fit(fit.xyz_score.to_numpy(),fit.rgb_score.to_numpy())
    fit_score = fusion.transform(fit.xyz_score.to_numpy(),fit.rgb_score.to_numpy())
    held_score = fusion.transform(held.xyz_score.to_numpy(),held.rgb_score.to_numpy())
    threshold = float(np.quantile(fit_score,.95))
    exceedance = float(np.mean(held_score > threshold))
    return dict(n_fit=len(fit),n_held=len(held),threshold=threshold,
                false_positive_rate=exceedance, deviation=abs(exceedance-.05))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    rows=[dict(category=c,**score(pd.read_csv(args.scores/c/"validation_scores.csv"))) for c in CATEGORIES]
    args.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output/"normal_development.csv",index=False)
    (args.output/"normal_development.json").write_text(json.dumps({"criterion": "mean absolute deviation from 5% normal exceedance", "value":float(np.mean([r["deviation"] for r in rows]))},indent=2)+"\n")


if __name__=="__main__":
    main()
