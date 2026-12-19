"""Class/defect detection errors with thresholds fitted only on normal validation."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
WORK=PROJECT.parent
PATCH=WORK/"LSFA/PatchCore"
sys.path.insert(0,str(PATCH))
from score_calibration import ModalityScoreFusion


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(evaluation, output):
    summary=read(evaluation/"per_class.csv") if (evaluation/"per_class.csv").exists() else [
        read(d/"metrics.csv")[0] for d in sorted(evaluation.iterdir()) if (d/"SUCCESS").is_file()]
    classes=[r["category"] for r in summary]
    assert len(set(classes))==len(classes)==10
    per_sample,selected=[],[]
    for cls in classes:
        folder=evaluation/cls
        marker=json.loads((folder/"SUCCESS").read_text())
        for name in ("test_scores.csv","validation_scores.csv","configuration.json"):
            assert marker["files"][name]==hashlib.sha256((folder/name).read_bytes()).hexdigest()
        checkpoint=json.loads((folder/"configuration.json").read_text())["checkpoint_sha256"]
        validation,test=(read(folder/f"{split}_scores.csv") for split in ("validation","test"))
        assert all(row["label"]=="0" for row in validation)
        assert all(len({r["sample_id"] for r in rows})==len(rows) for rows in (validation,test))
        def scores(rows,key):
            return np.asarray([float(r[key]) for r in rows])
        x,r=scores(validation,"xyz_score"),scores(validation,"rgb_score")
        cal=ModalityScoreFusion(method="zscore",alpha=.5).fit(x,r)
        f0_threshold=np.quantile(scores(validation,"fused_score"),.95)
        f2_threshold=np.quantile(cal.transform(x,r),.95)
        replay=cal.transform(scores(test,"xyz_score"),scores(test,"rgb_score"))
        np.testing.assert_allclose(replay,scores(test,"F2_score"),atol=1e-9,rtol=1e-9)
        group=[]
        for row in test:
            sid=row["sample_id"]
            defect=sid.split("/")[0]
            label=int(row["label"])
            assert label==int(defect!="good")
            f0,f2=float(row["fused_score"]),float(row["F2_score"])
            def outcome(score,threshold):
                return ("TP" if label else "FP") if score>threshold else ("FN" if label else "TN")
            result=dict(category=cls,split="test",sample_id=sid,defect_type=defect,label=label,
                        f0_outcome=outcome(f0,f0_threshold),f2_outcome=outcome(f2,f2_threshold),
                        f0_score=f0,f2_score=f2,f0_threshold=f0_threshold,f2_threshold=f2_threshold,
                        f2_margin=f2-f2_threshold,checkpoint_sha256=checkpoint)
            group.append(result)
        per_sample.extend(group)
        for outcome in ("TP","TN","FP","FN"):
            eligible=[r for r in group if r["f2_outcome"]==outcome]
            if eligible:
                # Pick the closest-to-threshold member of each outcome, deterministically.
                row=min(eligible,key=lambda r:(abs(r["f2_margin"]),r["sample_id"]))
                selected.append(dict(category=cls,split="test",sample_id=row["sample_id"],
                                     outcome=outcome,checkpoint_sha256=checkpoint))
        for row in sorted(validation,key=lambda r:r["sample_id"])[:2]:
            selected.append(dict(category=cls,split="validation",sample_id=row["sample_id"],
                                 outcome="Normal validation",checkpoint_sha256=checkpoint))
    assert len(per_sample)==1197
    groups=defaultdict(list)
    for r in per_sample:
        for variant in ("f0","f2"):
            groups[r["category"],"ALL",variant].append(r[f"{variant}_outcome"])
            groups[r["category"],r["defect_type"],variant].append(r[f"{variant}_outcome"])
    results=[]
    for (cls,defect,variant),labels in sorted(groups.items()):
        counts=Counter(labels)
        n_neg=counts["TN"]+counts["FP"]
        n_pos=counts["TP"]+counts["FN"]
        results.append(dict(category=cls,defect_type=defect,variant=variant.upper(),
             **{k:counts[k] for k in ("TP","TN","FP","FN")},n_total=len(labels),
             false_negative_rate=counts["FN"]/n_pos if n_pos else "",
             false_positive_rate=counts["FP"]/n_neg if n_neg else ""))
    save(output/"per_sample_outcomes.csv",per_sample)
    save(output/"errors_by_class_and_defect.csv",results)
    save(output/"feature_sample_plan.csv",selected)
    data=[r for r in results if r["defect_type"]=="ALL" and r["variant"]=="F2"]
    fig, axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained",sharey=True)
    for ax,key,title,count,total,color in zip(axes,("false_negative_rate","false_positive_rate"),
             ("Missed anomalies","False alarms"),("FN","FP"),("TP","TN"),("#ac493f","#2c728e")):
        bars=ax.barh([r["category"] for r in data],[100*r[key] for r in data],color=color)
        ax.bar_label(bars,labels=[f"{r[count]}/{r[count]+r[total]}" for r in data],padding=3)
        ax.set(xlabel="Error rate (%)",title=title)
        ax.set_xlim(0,max(12,ax.get_xlim()[1]*1.25))
    fig.suptitle("F2 detection errors · class-specific normal-validation P95")
    fig.savefig(output/"errors_by_class.png",dpi=160)
    plt.close(fig)
    worst=sorted(data,key=lambda r:r["false_negative_rate"],reverse=True)[:3]
    fig, axes=plt.subplots(1,len(worst),figsize=(12,3.8),layout="constrained",sharey=True)
    for ax, summary in zip(axes,worst):
        cls=summary["category"]
        for label,color,name in ((0,"#2c728e","Normal"),(1,"#ac493f","Anomaly")):
            margins=np.sort([r["f2_margin"] for r in per_sample if r["category"]==cls and r["label"]==label])
            ax.step(margins,np.arange(1,len(margins)+1)/len(margins),where="post",color=color,label=name)
        ax.axvline(0,color="#333333",linestyle="--",linewidth=1,label="P95 threshold")
        ax.set(title=cls.replace("_"," ").title(),xlabel="F2 score minus class threshold")
    axes[0].set_ylabel("Empirical cumulative fraction")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Normal and anomaly score overlap · three highest F2 miss rates")
    fig.savefig(output/"highest_miss_score_overlap.png",dpi=160)
    plt.close(fig)
    print(f"Verified {len(per_sample)} test samples; selected {len(selected)} features to extract.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,default=PROJECT/"06_loss_ablation/evaluation/LOSS3")
    p.add_argument("--output",type=Path,default=ROOT/"loss3")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    analyze(a.evaluation,a.output)
