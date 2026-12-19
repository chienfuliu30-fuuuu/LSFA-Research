"""Benchmark the real observed BS16 feature-count range using seeded synthetic vectors."""
import csv
import json
from pathlib import Path
from statistics import median

import torch
from benchmark_clc import ROOT, timed_cases, save_csv

def main():
    output=ROOT/"observed_counts"
    output.mkdir(exist_ok=False)
    rows=[]
    for p in sorted((ROOT.parent/"05_v6_joint/full_training").glob("epoch-*/loss_lr.csv")):
        with p.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    assert len(rows)==3320
    samples=sorted(rows,key=lambda r:int(r["valid_features"]))
    middle=median(int(a["valid_features"]) for a in samples)
    selected=[("min",samples[0]),("median",min(samples,key=lambda r:abs(int(r["valid_features"])-middle))),("max",samples[-1])]
    points=[dict(statistic=key,iteration=row["iteration"],n_valid=int(row["valid_features"])) for key,row in selected]
    save_csv(output/"observed_count_selection.csv",points)
    cases=[dict(suite="observed_count_replay",method=m,batch_size=16,n_valid=p["n_valid"],
                n_theoretical_max=50176,n_source="joint full training actual count; synthetic vectors",
                tile=2048 if m=="chunked" else 0,precision=prec,statistic=p["statistic"],source_iteration=p["iteration"])
           for p in points for prec in ("FP32","AMP_FP16") for m in ("dense","chunked")]
    torch.backends.cuda.matmul.allow_tf32=False
    timed_cases(cases,output,2,4)

if __name__=="__main__":
    main()
