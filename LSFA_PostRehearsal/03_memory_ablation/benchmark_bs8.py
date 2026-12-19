"""Reuse the existing memory ablation benchmark with BS8 as the only profile change."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_ablation import HERE, load_config, small_worker, csv_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant")
    a=p.parse_args()
    cfg=load_config()
    cfg["common"]["batch_size"]=8
    output=HERE/"benchmark_bs8"
    if a.variant:
        run=output/a.variant
        run.mkdir(exist_ok=False)
        small_worker(a.variant,run,cfg)
        return
    output.mkdir(exist_ok=False)
    rows=[]
    for variant in cfg["variants"]:
        proc=subprocess.run([sys.executable,__file__,"--variant",variant],check=False)
        path=output/variant/"result.json"
        if not path.is_file(): raise RuntimeError(f"{variant} exited {proc.returncode} without a result")
        row=json.loads(path.read_text())
        row["parent"]=rows[-1]["variant"] if rows else ""
        if rows and row["status"]==rows[-1]["status"]=="OK":
            for key in ("peak_allocated_bytes","peak_reserved_bytes","peak_cpu_rss_bytes","seconds_per_iteration","samples_per_second"):
                old=rows[-1][key]
                row[f"{key}_delta"]=row[key]-old
                row[f"{key}_delta_pct"]=100*(row[key]-old)/old
        rows.append(row)
        print(variant,row["status"],flush=True)
    csv_file(output/"benchmark.csv",rows)

if __name__=="__main__":
    main()
