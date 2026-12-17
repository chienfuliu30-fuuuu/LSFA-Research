"""Summarize verified training/evaluation artifacts without rerunning experiments."""
import csv
import hashlib
import json
from statistics import mean

from audit_step6 import ROOT, STEP6, read, sha

METRICS=("original_i_auroc_pct","original_p_auroc_pct","original_aupro_pct","f2_i_auroc_pct")


def main():
    results=[]
    all_classes=[]
    for i in range(7):
        variant=f"LOSS{i}"
        pilot=STEP6/"pilot" if i==5 else ROOT/"training"/variant
        evaluation=STEP6/"evaluation" if i==5 else ROOT/"evaluation"/variant
        r=dict(variant=variant,classes_evaluated=0,**dict.fromkeys(METRICS,"TBD"),
               checkpoint_sha256="N/A" if not i else "TBD",training_seconds="N/A" if not i else "TBD",
               samples_per_second="TBD",optimizer_updates="TBD",ifc_active_ratio="TBD",
               peak_gpu_allocated_bytes="TBD",peak_gpu_reserved_bytes="TBD",peak_cpu_rss_bytes="TBD",
               positive_negative_similarity_gap="TBD",nearest_neighbor_mean="TBD",
               rgb_feature_variance="TBD",xyz_feature_variance="TBD")
        if (pilot/"SUCCESS").exists():
            marker=json.loads((pilot/"SUCCESS").read_text())
            assert marker["configuration_sha256"]==sha(pilot/"configuration.json")
            t=json.loads((pilot/"training_summary.json").read_text())
            assert t["checkpoint_sha256"]==marker["adapter_sha256"]==sha(pilot/"final_checkpoint.pkl")
            curves=[row for ep in sorted(pilot.glob("epoch-*/loss_lr.csv")) for row in read(ep)]
            total=sum(e["wall_seconds"] for e in t["epochs"])
            exposure=sum(e["exposure"] for e in t["epochs"])
            r.update(checkpoint_sha256=t["checkpoint_sha256"],training_seconds=total,
              samples_per_second=exposure/total,optimizer_updates=sum(e["optimizer_updates"] for e in t["epochs"]),
              ifc_active_ratio=sum(float(row["memory_active_samples"]) for row in curves)/exposure,
              peak_gpu_allocated_bytes=max(e["peak_gpu_allocated_bytes"] for e in t["epochs"]),
              peak_gpu_reserved_bytes=max(e["peak_gpu_reserved_bytes"] for e in t["epochs"]))
            if (pilot/"resources.json").is_file():
                r["peak_cpu_rss_bytes"]=json.loads((pilot/"resources.json").read_text())["peak_cpu_rss_bytes"]
            for key,field in (("positive_negative_similarity_gap","cosine_gap"),("nearest_neighbor_mean","nearest_neighbor_mean"),
                              ("rgb_feature_variance","rgb_feature_variance"),("xyz_feature_variance","xyz_feature_variance")):
                values=[float(e[field]) for e in curves if e.get(field) not in ("",None,"nan")]
                if values:r[key]=mean(values)
        categories=[]
        for output in sorted(evaluation.glob("*/SUCCESS")):
            path=output.parent
            marker=json.loads(output.read_text())
            assert all(sha(path/k)==v for k,v in marker["files"].items())
            cfg=json.loads((path/"configuration.json").read_text())
            assert hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()==marker["configuration_sha256"]
            if i:
                assert cfg["checkpoint_sha256"]==r["checkpoint_sha256"]
            else:
                assert cfg["adapter"]=="none"
            row=read(path/"metrics.csv")[0]
            categories.append(row)
            all_classes.append(dict(variant=variant,**row))
        r["classes_evaluated"]=len(categories)
        if len(categories)==10:
            assert sum(int(row["n_test"]) for row in categories)==1197
            assert sum(int(row["n_validation"]) for row in categories)==294
            r.update({k:mean(float(e[k]) for e in categories) for k in METRICS})
        results.append(r)
    for name,data in (("loss_summary.csv",results),("evaluation_per_class.csv",all_classes)):
        if data:
            with (ROOT/name).open("w",newline="") as f:
                writer=csv.DictWriter(f,data[0].keys());writer.writeheader();writer.writerows(data)
    hashes={p.read_text().strip() for p in (ROOT/"training").glob("*/initial_weights.sha256")}
    assert len(hashes)<=1, "Initial adapters differ"


if __name__=="__main__":
    main()
