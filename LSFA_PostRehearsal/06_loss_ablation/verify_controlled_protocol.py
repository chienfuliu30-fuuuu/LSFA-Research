"""Check completed loss experiments against the archived two-epoch protocol."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from audit_step6 import ROOT, STEP6, WORK, read, sha, verify
from summarize_loss import main as summarize

METRICS=("original_i_auroc_pct","original_p_auroc_pct","original_aupro_pct","f2_i_auroc_pct")
PARENTS={"LOSS0":None,"LOSS1":"LOSS0","LOSS2":"LOSS1","LOSS3":"LOSS2",
         "LOSS4":"LOSS3","LOSS5":"LOSS4","LOSS6":"LOSS4"}


def load(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    baseline,history,macro,_,mark=verify()
    initial={}
    schedules={}
    flags=load(ROOT/"configurations.json")
    baseline_curves=[r for ep in sorted((STEP6/"pilot").glob("epoch-*/loss_lr.csv")) for r in read(ep)]
    fields=("iteration","learning_rate","valid_features","local_valid_counts_by_class")
    samples={}
    summaries=[]
    for variant in PARENTS:
        pilot=STEP6/"pilot" if variant=="LOSS5" else ROOT/"training"/variant
        evaluation=STEP6/"evaluation" if variant=="LOSS5" else ROOT/"evaluation"/variant
        if variant!="LOSS0":
            cfg=load(pilot/"configuration.json")
            training=load(pilot/"training_summary.json")
            checkpoint=load(pilot/"SUCCESS")
            assert all(cfg[key]==value for key,value in baseline.items())
            assert checkpoint["configuration_sha256"]==sha(pilot/"configuration.json")
            assert checkpoint["adapter_sha256"]==sha(pilot/"final_checkpoint.pkl")
            assert training["checkpoint_sha256"]==checkpoint["adapter_sha256"]
            assert len(training["epochs"])==2
            assert training["adapter_count"]==1 and training["adapter_parameters"]==24006400
            if variant!="LOSS5":
                assert cfg["baseline_configuration_sha256"]==mark["configuration_sha256"]
                assert set(cfg["loss_flags"])==set(flags[variant])
                assert cfg["loss_variant"]==variant
                assert all(sha(ROOT/k)==v for k,v in cfg["loss_code_sha256"].items())
                initial[variant]=(pilot/"initial_weights.sha256").read_text().strip()
            curves=[]
            for ep,expected in zip(training["epochs"],history["epochs"]):
                assert (ep["exposure"],ep["iterations"],ep["per_class_exposure"])==(
                    expected["exposure"],expected["iterations"],expected["per_class_exposure"])
                folder=pilot/f"epoch-{ep['epoch']:02}"
                assert load(folder/"SUCCESS")["adapter_sha256"]==sha(folder/"adapter.pkl")
                assert load(folder/"SUCCESS")["configuration_sha256"]==checkpoint["configuration_sha256"]
                curves.extend(read(folder/"loss_lr.csv"))
            assert len(curves)==len(baseline_curves)==332
            assert all(all(a[k]==b[k] for k in fields) for a,b in zip(curves,baseline_curves))
            schedules[variant]=sum(e["optimizer_updates"] for e in training["epochs"])
        categories=[]
        for run in sorted(evaluation.iterdir()):
            if not (run/"SUCCESS").is_file():continue
            marker=load(run/"SUCCESS")
            cfg=load(run/"configuration.json")
            assert marker["configuration_sha256"]==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
            assert not cfg["independent_norm"] and not cfg["independent_coreset"]
            assert cfg["calibration"]=="F2 Normal-only Z-score, Image-level"
            assert all(sha(WORK/k)==v for k,v in cfg["source_sha256"].items())
            assert all(sha(run/k)==v for k,v in marker["files"].items())
            if variant!="LOSS0": assert cfg["checkpoint_sha256"]==checkpoint["adapter_sha256"]
            else: assert cfg["adapter"]=="none"
            for split in ("validation","test"):
                records=read(run/f"{split}_scores.csv")
                key=(run.name,split)
                ids={r["sample_id"]:r["label"] for r in records}
                assert len(ids)==len(records)
                if key in samples: assert ids==samples[key]
                else: samples[key]=ids
                if split=="validation":assert set(ids.values())=={"0"}
            categories.append(read(run/"metrics.csv")[0])
        assert len({r["category"] for r in categories})==10
        row=dict(variant=variant,parent=PARENTS[variant] or "",**{k:mean(float(r[k]) for r in categories) for k in METRICS})
        summaries.append(row)
    assert len(set(initial.values()))==1 and len(initial)==5
    assert sum(len(v) for (_,split),v in samples.items() if split=="test")==1197
    assert sum(len(v) for (_,split),v in samples.items() if split=="validation")==294
    by_variant={r["variant"]:r for r in summaries}
    for row in summaries:
        previous=by_variant.get(row["parent"])
        for k in METRICS:
            row["delta_"+k]=row[k]-previous[k] if previous else ""
    write(ROOT/"controlled_parent_deltas.csv",summaries)
    (ROOT/"controlled_protocol_verification.json").write_text(json.dumps(dict(status="PASS",
      variants_evaluated=7,class_results=70,training_variants=6,actual_lr_and_valid_feature_histogram_match=True,
      same_initial_hashes_new_variants=initial,loss5_initialization_provenance="Verified original seed and source; no archived initial-weight hash",
      train_exposure=5312,iterations=332,optimizer_updates=schedules,test_samples=1197,normal_validation_samples=294,
      sample_ids_and_labels_match=True),indent=2)+"\n")
    summarize()
    print("PASS: fixed protocol, all 70 class results, exact LR trajectories, valid-feature class histograms and IDs.")


if __name__=="__main__":main()
