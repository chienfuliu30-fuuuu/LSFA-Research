"""Evaluate one class using a fresh original PatchCore bank and separate normal-only F2."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]
PATCH=WORK/"LSFA/PatchCore"
sys.path.insert(0,str(PATCH))
from score_calibration import ModalityScoreFusion

CLASSES=("bagel","cable_gland","carrot","cookie","dowel","foam","peach","potato","rope","tire")


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def run(pilot,category,output):
    marker=json.loads((pilot/"SUCCESS").read_text())
    weight=pilot/"final_checkpoint.pkl"
    assert marker["adapter_sha256"]==sha(weight) and marker["configuration_sha256"]==sha(pilot/"configuration.json")
    source_files=[Path(__file__).resolve(),PATCH/"m3dm_runner.py",PATCH/"evaluate_v6_calibration.py",
                  PATCH/"feature_extractors/features_double_lib.py",PATCH/"score_calibration.py"]
    cfg=dict(category=category,checkpoint_sha256=marker["adapter_sha256"], independent_norm=False,
             independent_coreset=False,calibration="F2 Normal-only Z-score, Image-level",
             source_sha256={p.relative_to(WORK).as_posix():sha(p) for p in source_files})
    config_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if output.exists():
        status=json.loads((output/"SUCCESS").read_text())
        assert status["configuration_sha256"]==config_hash
        assert all(sha(output/name)==checksum for name,checksum in status["files"].items())
        print(f"Verified {category}; skipped.")
        return
    output.mkdir(parents=True)
    (output/"configuration.json").write_text(json.dumps(cfg,indent=2)+"\n")
    os.chdir(PATCH)
    import numpy as np
    import pandas as pd
    import torch
    from evaluate_v6_calibration import (M3DM,check_inference_mode,clear_history,
                                        get_data_loader,get_validation_loader,extract_scores)
    from sklearn.metrics import roc_auc_score
    from utils.au_pro_util import calculate_au_pro

    args=argparse.Namespace(method_name="DINO+Point_MAE",memory_bank="multiple",
         rgb_backbone_name="vit_base_patch8_224_dino",xyz_backbone_name="Point_MAE",
         fusion_module_path="checkpoints/checkpoint-0.pth",group_size=128,num_group=1024,
         classname=CLASSES.index(category),epoch=1,max_sample=400,save_feature=False,
         disable_adapter=False,independent_norm=False,independent_coreset=False,
         weightpath=str(weight),modality="xyz",caption="v6_joint",accfile=str(output/"acc.txt"),
         score_diagnostics=str(output))
    runner=M3DM(args)
    runner.fit(category)
    method=runner.methods[args.method_name]
    check_inference_mode(method)
    val=extract_scores(method,get_validation_loader(category),"validation")
    assert set(val["label"])=={0}
    val.to_csv(output/"validation_scores.csv",index=False)
    samples,masks,maps=[],[],[]
    loader=get_data_loader("test",class_name=category,img_size=224)
    with torch.no_grad():
        for sample,mask,label,paths in loader:
            clear_history(method)
            method.predict(sample,mask,label)
            path=Path(paths[0])
            samples.append(dict(method.diagnostic_rows[0],sample_id=f"{path.parent.parent.name}/{path.stem}"))
            maps.append(method.predictions[0].copy())
            masks.append(mask.squeeze().numpy())
    test=pd.DataFrame(samples)
    assert len(test)==len(loader.dataset) and not test["sample_id"].duplicated().any()
    original=100*roc_auc_score(test.label,test.fused_score)
    p=100*roc_auc_score(np.concatenate([m.ravel() for m in masks]),np.concatenate([m.ravel() for m in maps]))
    pro=100*calculate_au_pro(masks,maps)[0]
    fusion=ModalityScoreFusion(method="zscore",alpha=.5).fit(val.xyz_score.to_numpy(),val.rgb_score.to_numpy())
    test["F2_score"]=fusion.transform(test.xyz_score.to_numpy(),test.rgb_score.to_numpy())
    f2=100*roc_auc_score(test.label,test.F2_score)
    test.to_csv(output/"test_scores.csv",index=False)
    (output/"f2_parameters.json").write_text(json.dumps(fusion.parameters(),indent=2)+"\n")
    metrics=dict(category=category,original_i_auroc_pct=original,original_p_auroc_pct=p,original_aupro_pct=pro,
                 f2_i_auroc_pct=f2,f2_delta_pp=f2-original,n_validation=len(val),n_test=len(test),
                 rgb_bank_rows=len(method.patch_rgb_lib),xyz_bank_rows=len(method.patch_xyz_lib))
    with (output/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,metrics.keys());writer.writeheader();writer.writerow(metrics)
    files={p.name:sha(p) for p in output.iterdir() if p.is_file()}
    (output/"SUCCESS").write_text(json.dumps(dict(configuration_sha256=config_hash,files=files))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot",type=Path)
    parser.add_argument("category",choices=CLASSES)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    run(a.pilot.resolve(),a.category,a.output.resolve())


if __name__=="__main__":
    main()
