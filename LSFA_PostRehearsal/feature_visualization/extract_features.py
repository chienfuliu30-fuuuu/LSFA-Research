"""Extract pooled post-adapter features for a bounded list of scored samples."""
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from analyze_errors import ROOT, PROJECT, PATCH, read, save, plt


def draw(output, entries, rgb, xyz):
    classes=sorted({row["category"] for row in entries})
    colors={cls:plt.get_cmap("tab10")(i) for i,cls in enumerate(classes)}
    marks={"Normal validation":"P","TP":"^","TN":"o","FP":"s","FN":"X"}
    fig, axes=plt.subplots(1,2,figsize=(12,5.6),layout="constrained")
    distance_rows=[dict(row) for row in entries]
    for ax,name,vectors in zip(axes,("RGB","XYZ"),(rgb,xyz)):
        vectors=normalize(vectors)
        fit=PCA(n_components=2)
        normal_ids=[i for i,row in enumerate(entries) if row["split"]=="validation"]
        fit.fit(vectors[normal_ids])
        positions=fit.transform(vectors)
        for i,row in enumerate(entries):
            outcome=row["outcome"]
            ax.scatter(*positions[i],marker=marks[outcome],color=colors[row["category"]],
                       s=66 if outcome in ("FN","FP") else 29,alpha=.88)
            distances=[(1-float(vectors[i] @ vectors[j]),entries[j]["category"]) for j in normal_ids if i!=j]
            own=[d for d,c in distances if c==row["category"]]
            other=[(d,c) for d,c in distances if c!=row["category"]]
            if own and other:
                dist,alias=min(other)
                distance_rows[i].update({f"{name}_nearest_same_class_cosine_distance":min(own),
                    f"{name}_nearest_other_class_cosine_distance":dist,
                    f"{name}_nearest_other_class":alias})
        ax.set(title=f"{name} · post-adapter pooled features",
               xlabel=f"PC1 ({100*fit.explained_variance_ratio_[0]:.1f}% on normal reference)",
               ylabel=f"PC2 ({100*fit.explained_variance_ratio_[1]:.1f}%)")
        ax.grid(alpha=.18)
    handles=[plt.Line2D([],[],marker="o",color=c,linestyle="",label=k) for k,c in colors.items()]
    handles.extend(plt.Line2D([],[],marker=m,color="black",linestyle="",label=k) for k,m in marks.items())
    fig.legend(handles=handles,loc="outside lower center",ncol=8)
    fig.savefig(output/"adapter_feature_pca.png",dpi=170)
    plt.close(fig)
    save(output/"feature_neighbors.csv",distance_rows)


def extract(output, checkpoint, category=None):
    import torch
    from torch.nn.functional import adaptive_avg_pool2d
    from data.mvtec3d import MVTec3DTest, mvtec3d_classes
    from data.mvtec3d_validation import get_validation_loader
    from feature_extractors.dino_pointmae_features_double_lib import DoubleRGBPointFeatures
    from evaluate_v6_calibration import check_inference_mode

    checkpoint=checkpoint.resolve()
    with checkpoint.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else None
        if digest is None:
            checksum=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b""): checksum.update(block)
            digest=checksum.hexdigest()
    entries=read(output/"feature_sample_plan.csv")
    if category:
        entries=[row for row in entries if row["category"]==category]
    assert entries and {r["checkpoint_sha256"] for r in entries}=={digest}
    os.chdir(PATCH)
    order=mvtec3d_classes()
    entries_out,rgb,xyz=[],[],[]
    for cls in sorted({row["category"] for row in entries}):
        args=SimpleNamespace(method_name="DINO+Point_MAE",memory_bank="multiple",
            rgb_backbone_name="vit_base_patch8_224_dino",xyz_backbone_name="Point_MAE",
            fusion_module_path="checkpoints/checkpoint-0.pth",group_size=128,num_group=1024,
            classname=order.index(cls),epoch=1,max_sample=400,save_feature=False,disable_adapter=False,
            independent_norm=False,independent_coreset=False,weightpath=str(checkpoint),modality="xyz",
            caption="feature_visualization",accfile=str(output/"unused.txt"),score_diagnostics=None)
        model=DoubleRGBPointFeatures(args)
        model.eval()
        check_inference_mode(model)
        for split in ("validation","test"):
            ds=get_validation_loader(cls).dataset if split=="validation" else MVTec3DTest(cls,224)
            def sample_id(path):
                p=Path(path)
                return f"{p.parent.parent.name}/{p.stem}"
            positions={sample_id(paths[0]):i for i,paths in enumerate(ds.img_paths)}
            for row in (r for r in entries if r["category"]==cls and r["split"]==split):
                sample,mask,label,path=ds[positions[row["sample_id"]]]
                assert sample_id(path)==row["sample_id"]
                batched=torch.utils.data.default_collate([sample])
                captured=[]
                def capture(x,r,*unused):
                    foreground=adaptive_avg_pool2d((batched[1]!=0).all(1,keepdim=True).float(),(56,56)).flatten()>0
                    if len(x)!=len(r) or len(x)!=len(foreground) or not foreground.any():
                        raise ValueError("Unexpected spatial feature shape or empty foreground")
                    captured.append((r[foreground].float().mean(0).numpy(),x[foreground].float().mean(0).numpy()))
                model.compute_s_s_map=capture
                with torch.no_grad():
                    model.predict(batched,mask,label)
                rgb_feature,xyz_feature=captured[0]
                rgb.append(rgb_feature);xyz.append(xyz_feature);entries_out.append(row)
        del model
        torch.cuda.empty_cache()
        print(f"{cls}: pooled RGB/XYZ features ready",flush=True)
    suffix=f"_{category}" if category else ""
    np.savez_compressed(output/f"adapter_features{suffix}.npz",rgb=rgb,xyz=xyz)
    save(output/f"feature_index{suffix}.csv",entries_out)
    if not category:
        draw(output,entries_out,np.asarray(rgb),np.asarray(xyz))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"loss3")
    p.add_argument("--checkpoint",type=Path,default=PROJECT/"06_loss_ablation/training/LOSS3/final_checkpoint.pkl")
    p.add_argument("--category",help="Extract one category for a GPU smoke test.")
    a=p.parse_args()
    extract(a.output.resolve(),a.checkpoint,a.category)
