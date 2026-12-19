"""Select and export TP/FN/TN/FP heatmaps using the exact scored adapter and class bank."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from analyze_errors import ROOT, PROJECT, PATCH, read, save, plt, ModalityScoreFusion

MODES=("rgb","xyz","fused")
CLASSES=("bagel","cable_gland","carrot","cookie","dowel","foam","peach","potato","rope","tire")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def select(path, category, defect, amount, policy, plan):
    candidates=[row for row in read(path) if row["category"]==category]
    if policy=="pca":
        if defect:
            raise ValueError("Use --policy strong together with --defect.")
        keys={row["sample_id"] for row in read(plan)
              if row["category"]==category and row["split"]=="test"}
        candidates=[row for row in candidates if row["sample_id"] in keys]
    selected=[]
    for outcome in ("TP","FN","TN","FP"):
        rows=[r for r in candidates if r["f2_outcome"]==outcome and
              (not defect or r["label"]=="0" or r["defect_type"]==defect)]
        rows.sort(key=lambda r:(-abs(float(r["f2_margin"])),r["sample_id"]))
        selected.extend(rows[:amount])
    if not selected:
        raise ValueError(f"No matching cases: {category}/{defect or 'all'}")
    if defect and not any(r["label"]=="1" for r in selected):
        raise ValueError(f"No anomaly samples for {category}/{defect}")
    return selected


def render(path, cases, limits):
    titles=("RGB image","Ground truth","RGB anomaly","XYZ anomaly","Original fused anomaly")
    fig, axes=plt.subplots(len(cases),5,figsize=(13,2.9*len(cases)),squeeze=False,layout="constrained")
    colorbars={}
    for row,(metadata,rgb,mask,maps) in zip(axes,cases):
        for ax,key,a,title in zip(row,("image","gt",*MODES),(rgb,mask,*(maps[k] for k in MODES)),titles):
            options=dict(cmap="inferno",vmin=limits[key][0],vmax=limits[key][1]) if key in MODES else {}
            if key=="gt":
                options=dict(cmap="gray",vmin=0,vmax=1)
            art=ax.imshow(a,**options)
            ax.axis("off")
            if row[0] is axes[0,0]:
                ax.set_title(title)
            if key in MODES:
                colorbars[key]=art
        row[0].text(.5,-.07,f"{metadata['f2_outcome']} · {metadata['sample_id']}\n"
                    f"F2 {float(metadata['f2_score']):.2f} / P95 {float(metadata['f2_threshold']):.2f}",
                    transform=row[0].transAxes,ha="center",va="top",fontsize=9)
    for i,key in enumerate(MODES,start=2):
        fig.colorbar(colorbars[key],ax=axes[:,i],shrink=.65,location="bottom")
    fig.suptitle(f"{cases[0][0]['category']} · F2 outcomes and original pixel anomaly maps")
    fig.savefig(path,dpi=155)
    plt.close(fig)


def limits_from_normal(maps):
    limits={}
    for key in MODES:
        low,high=np.quantile(np.concatenate([value[key].ravel() for value in maps]),[.01,.99])
        if not np.isfinite([low,high]).all() or low>=high:
            raise ValueError(f"Invalid normal validation color range: {key}")
        limits[key]=[float(low),float(high)]
    return limits


def export(args, selected, output):
    import sys
    import torch

    sys.path.insert(0,str(PROJECT/"01_qualitative"))
    from export_raw_maps import collect_maps
    from evaluate_v6_calibration import (M3DM, check_inference_mode, clear_history, get_data_loader,
                                         get_validation_loader)
    eval_dir=args.evaluation.resolve()/args.category
    archive=json.loads((eval_dir/"SUCCESS").read_text())
    for name in ("configuration.json","validation_scores.csv","test_scores.csv"):
        if sha(eval_dir/name)!=archive["files"][name]:
            raise ValueError(f"Evaluation artifact changed: {name}")
    old_config=json.loads((eval_dir/"configuration.json").read_text())
    for path, checksum in old_config["source_sha256"].items():
        if sha(PROJECT.parent/path)!=checksum:
            raise ValueError(f"Evaluation source changed: {path}")
    checkpoint=args.checkpoint.resolve()
    checksum=sha(checkpoint)
    if (checksum!=old_config["checkpoint_sha256"] or old_config["independent_norm"]
            or old_config["independent_coreset"] or {r["checkpoint_sha256"] for r in selected}!={checksum}):
        raise ValueError("Selected cases and original LOSS3 configuration do not match the checkpoint")
    validation={r["sample_id"]:r for r in read(eval_dir/"validation_scores.csv")}
    test={r["sample_id"]:r for r in read(eval_dir/"test_scores.csv")}
    cal=ModalityScoreFusion(method="zscore",alpha=.5).fit(
        [float(r["xyz_score"]) for r in validation.values()],[float(r["rgb_score"]) for r in validation.values()])
    def check(scores,ref):
        if int(scores["label"])!=int(ref["label"]):
            raise ValueError(f"Label differs: {ref['sample_id']}")
        for key in ("rgb_score","xyz_score","fused_score"):
            np.testing.assert_allclose(float(scores[key]),float(ref[key]),rtol=1e-6,atol=1e-7,
                                       err_msg=f"{ref['sample_id']} {key}")
    os.chdir(PATCH)
    settings=SimpleNamespace(method_name="DINO+Point_MAE",memory_bank="multiple",
        rgb_backbone_name="vit_base_patch8_224_dino",xyz_backbone_name="Point_MAE",
        fusion_module_path="checkpoints/checkpoint-0.pth",group_size=128,num_group=1024,
        classname=CLASSES.index(args.category),epoch=1,max_sample=400,save_feature=False,
        disable_adapter=False,independent_norm=False,independent_coreset=False,weightpath=str(checkpoint),
        modality="xyz",caption="case_heatmaps",accfile=str(output/"unused.txt"),score_diagnostics=str(output))
    runner=M3DM(settings)
    runner.fit(args.category)
    method=runner.methods[settings.method_name]
    check_inference_mode(method)
    def sample_id(path):
        p=Path(path)
        return f"{p.parent.parent.name}/{p.stem}"
    cases=[]
    seen=set()
    normals=[]
    with torch.no_grad():
        for batch in get_validation_loader(args.category):
            maps,mask,_,scores,path=collect_maps(method,batch,clear_history)
            sid=sample_id(path)
            if sid in seen or scores["label"]!=0 or mask.any():
                raise ValueError(f"Unexpected normal validation sample: {sid}")
            check(scores,validation[sid])
            seen.add(sid)
            normals.append(maps)
        if seen != validation.keys():
            raise ValueError("Incomplete Normal Validation coverage")
        limits=limits_from_normal(normals)
        dataset=get_data_loader("test",class_name=args.category,img_size=224).dataset
        indices={sample_id(rgb):i for i,(rgb,_) in enumerate(dataset.img_paths)}
        for metadata in selected:
            sid=metadata["sample_id"]
            batch=torch.utils.data.default_collate([dataset[indices[sid]]])
            maps,mask,_,scores,path=collect_maps(method,batch,clear_history)
            if sample_id(path)!=sid:
                raise ValueError(f"Test loader ID differs: {sid}")
            check(scores,test[sid])
            value=float(cal.transform([scores["xyz_score"]],[scores["rgb_score"]])[0])
            np.testing.assert_allclose(value,float(metadata["f2_score"]),rtol=1e-6,atol=1e-7)
            with Image.open(path) as image:
                rgb=np.array(image.convert("RGB").resize((mask.shape[1],mask.shape[0]),Image.Resampling.BICUBIC))
            filename=f"{metadata['f2_outcome']}_{sid.replace('/','_')}.npz"
            np.savez_compressed(output/filename,rgb_image=rgb,gt_mask=mask,sample_id=sid,
                                checkpoint_sha256=checksum,**maps)
            cases.append((dict(metadata,raw_npz=filename),rgb,mask,maps))
    render(output/"case_heatmaps.png",cases,limits)
    save(output/"cases.csv",[case[0] for case in cases])
    (output/"provenance.json").write_text(json.dumps(dict(checkpoint_sha256=checksum,
        category=args.category,color_scale="per modality, normal validation pooled pixel P1-P99",
        pixel_fusion="original SVM fusion",outcome="image-level F2 at normal validation P95",
        limits=limits,n_validation=len(seen)),indent=2)+"\n")
    (output/"SUCCESS").touch()
    print(f"Verified and rendered {len(cases)} cases for {args.category}.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--category",choices=CLASSES,required=True)
    p.add_argument("--defect",help="Restrict TP and FN to the same defect type.")
    p.add_argument("--policy",choices=("strong","pca"),default="strong")
    p.add_argument("--per-outcome",type=int,default=1)
    p.add_argument("--artifacts",type=Path,default=ROOT/"loss3")
    p.add_argument("--evaluation",type=Path,default=PROJECT/"06_loss_ablation/evaluation/LOSS3")
    p.add_argument("--checkpoint",type=Path,default=PROJECT/"06_loss_ablation/training/LOSS3/final_checkpoint.pkl")
    p.add_argument("--output",type=Path)
    p.add_argument("--list",action="store_true",help="View selected cases without GPU.")
    a=p.parse_args()
    if a.per_outcome<1:
        p.error("--per-outcome must be positive")
    selected=select(a.artifacts/"per_sample_outcomes.csv",a.category,a.defect,a.per_outcome,
                    a.policy,a.artifacts/"feature_sample_plan.csv")
    if a.list:
        for row in selected:
            print(row["f2_outcome"],row["sample_id"],f"score={float(row['f2_score']):.3f}",
                  f"threshold={float(row['f2_threshold']):.3f}")
        return
    default=a.artifacts/"heatmaps"/"_".join((a.category,a.policy,a.defect or "all"))
    output=(a.output or default).resolve()
    output.mkdir(parents=True,exist_ok=False)
    export(a,selected,output)


if __name__=="__main__":
    main()
