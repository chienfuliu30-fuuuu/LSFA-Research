"""Validate archived Pilot metadata and write data for Step 7 without running inference."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]
STEP6=ROOT.parent/"05_v6_joint"


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))


def verify():
    p=STEP6/"pilot"
    c=json.loads((p/"configuration.json").read_text())
    report=json.loads((p/"training_summary.json").read_text())
    marker=json.loads((p/"SUCCESS").read_text())
    assert marker["configuration_sha256"]==sha(p/"configuration.json")
    assert marker["adapter_sha256"]==report["checkpoint_sha256"]==sha(p/"final_checkpoint.pkl")
    assert all(sha(WORK/source)==value for source,value in c["source_sha256"].items())
    expected=dict(batch_size=16,accum_iter=2,pilot_epochs=2,lr=.0003,min_lr=.000001,seed=0,
                  clc_tile=2048,ifc_chunk=4096,ifc_warmup=0,local_capacity=60000,global_capacity=100,
                  warmup_epochs=1,amp=True,lr_schedule_mode="update",adapters=1,sdpa=True,strategy="joint")
    assert all(c[k]==v for k,v in expected.items())
    assert report["adapter_count"]==1 and report["adapter_parameters"]==24006400
    assert [(e["iterations"],e["optimizer_updates"],e["exposure"]) for e in report["epochs"]]==[(166,83,2656)]*2
    log=(p/"training.log").read_text()
    rates=re.findall(r"\[LR Update\] Update=(\d+)/166, LR=([0-9.]+)",log)
    assert [int(i) for i,_ in rates][-166:]==list(range(1,167))
    feature=[]
    for epoch in (1,2):
        run=p/f"epoch-{epoch:02}"
        m=json.loads((run/"SUCCESS").read_text())
        assert m["configuration_sha256"]==marker["configuration_sha256"] and m["adapter_sha256"]==sha(run/"adapter.pkl")
        if epoch==2:assert m["adapter_sha256"]==marker["adapter_sha256"]
        rows=read(run/"loss_lr.csv")
        assert [int(r["iteration"]) for r in rows]==list(range((epoch-1)*166,epoch*166))
        feature.extend(dict(epoch=epoch,**{k:r[k] for k in ("iteration","valid_features","local_cross_class_negative_fraction",
                                                            "global_cross_class_negative_fraction")}) for r in rows)
    evaluation=STEP6/"evaluation"
    per=read(evaluation/"per_class.csv");macro=read(evaluation/"macro.csv")[0]
    assert len({r["category"] for r in per})==10
    for row in per:
        run=evaluation/row["category"]
        m=json.loads((run/"SUCCESS").read_text())
        cfg=json.loads((run/"configuration.json").read_text())
        assert cfg["checkpoint_sha256"]==marker["adapter_sha256"]
        assert hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()==m["configuration_sha256"]
        assert all(sha(run/name)==value for name,value in m["files"].items())
        assert row==read(run/"metrics.csv")[0]
    assert all(math.isclose(float(value),mean(float(r[k]) for r in per),abs_tol=1e-12) for k,value in macro.items())
    assert sum(int(r["n_test"]) for r in per)==1197 and sum(int(r["n_validation"]) for r in per)==294
    return c,report,macro,feature,marker


if __name__=="__main__":
    config,training,metrics,feature,marker=verify()
    with (ROOT/"actual_feature_statistics.csv").open("w",newline="") as f:
        fields=["scope","n_iterations","mean_valid_features","max_valid_features","mean_local_cross_class_fraction",
                "mean_global_cross_class_fraction","global_fraction_defined_iterations"]
        writer=csv.DictWriter(f,fields);writer.writeheader()
        for scope in ("epoch_1","epoch_2","all"):
            selected=[r for r in feature if scope=="all" or r["epoch"]==int(scope[-1])]
            counts=[int(r["valid_features"]) for r in selected]
            fractions=lambda k:[float(r[k]) for r in selected if r[k]!=""]
            g=fractions("global_cross_class_negative_fraction")
            writer.writerow(dict(scope=scope,n_iterations=len(counts),mean_valid_features=mean(counts),
              max_valid_features=max(counts),mean_local_cross_class_fraction=mean(fractions("local_cross_class_negative_fraction")),
              mean_global_cross_class_fraction=mean(g),global_fraction_defined_iterations=len(g)))
    (ROOT/"baseline.json").write_text(json.dumps(dict(configuration=config,training=training,evaluation=metrics,marker=marker,
       lr_schedule_horizon_updates=166,optimizer="AdamW; betas=(0.9,0.95), weight_decay=0.01",amp="V6 NativeScaler backed by CUDA GradScaler"),indent=2)+"\n")
    print("PASS: archived pilot, source and epoch hashes, 166-update LR horizon, ten evaluations and score coverage.")
