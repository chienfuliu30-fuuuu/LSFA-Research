"""No-adapter control with original PatchCore fusion and separate normal-only F2."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from audit_step6 import ROOT, STEP6, WORK, sha
sys.path.insert(0,str(STEP6))
from evaluate_joint import CLASSES, PATCH


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category",choices=CLASSES)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    out=a.output.resolve()
    cfg=dict(category=a.category,adapter="none",seed=0,independent_norm=False,independent_coreset=False,
             calibration="F2 Normal-only Z-score, Image-level",
             source_sha256={p.relative_to(WORK).as_posix():sha(p) for p in (
                Path(__file__).resolve(),PATCH/"m3dm_runner.py",PATCH/"evaluate_v6_calibration.py",
                PATCH/"feature_extractors/features_double_lib.py",PATCH/"score_calibration.py")})
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if out.exists():
        mark=json.loads((out/"SUCCESS").read_text())
        assert mark["configuration_sha256"]==cfg_hash
        assert all(sha(out/name)==checksum for name,checksum in mark["files"].items())
        print(f"Verified LOSS0/{a.category}; skipped.")
        return
    out.mkdir(parents=True)
    (out/"configuration.json").write_text(json.dumps(cfg,indent=2)+"\n")
    os.chdir(PATCH)
    import numpy as np
    import pandas as pd
    import torch
    from evaluate_v6_calibration import (M3DM,check_inference_mode,clear_history,extract_scores,
                                         get_data_loader,get_validation_loader)
    from score_calibration import ModalityScoreFusion
    from sklearn.metrics import roc_auc_score
    from utils.au_pro_util import calculate_au_pro

    args=argparse.Namespace(method_name="DINO+Point_MAE",memory_bank="multiple",
         rgb_backbone_name="vit_base_patch8_224_dino",xyz_backbone_name="Point_MAE",
         fusion_module_path="checkpoints/checkpoint-0.pth",group_size=128,num_group=1024,
         classname=CLASSES.index(a.category),epoch=1,max_sample=400,save_feature=False,
         disable_adapter=True,independent_norm=False,independent_coreset=False,weightpath="",
         modality="xyz",caption="loss0",accfile=str(out/"acc.txt"),score_diagnostics=str(out))
    runner=M3DM(args)
    runner.fit(a.category)
    method=runner.methods[args.method_name]
    assert method.disable_adapter
    # The unused adapter module can remain in training mode, while the active backbone must be in eval mode.
    method.fusion_block.eval()
    check_inference_mode(method)
    val=extract_scores(method,get_validation_loader(a.category),"validation")
    assert set(val.label)=={0}
    val.to_csv(out/"validation_scores.csv",index=False)
    entries,masks,maps=[],[],[]
    loader=get_data_loader("test",class_name=a.category,img_size=224)
    with torch.no_grad():
        for sample,mask,label,paths in loader:
            clear_history(method)
            method.predict(sample,mask,label)
            path=Path(paths[0])
            entries.append(dict(method.diagnostic_rows[0],sample_id=f"{path.parent.parent.name}/{path.stem}"))
            masks.append(mask.squeeze().numpy())
            maps.append(method.predictions[0].copy())
    data=pd.DataFrame(entries)
    assert len(data)==len(loader.dataset) and not data.sample_id.duplicated().any()
    fusion=ModalityScoreFusion(method="zscore",alpha=.5).fit(val.xyz_score.to_numpy(),val.rgb_score.to_numpy())
    data["F2_score"]=fusion.transform(data.xyz_score.to_numpy(),data.rgb_score.to_numpy())
    f0=100*roc_auc_score(data.label,data.fused_score)
    f2=100*roc_auc_score(data.label,data.F2_score)
    data.to_csv(out/"test_scores.csv",index=False)
    (out/"f2_parameters.json").write_text(json.dumps(fusion.parameters(),indent=2)+"\n")
    metrics=dict(category=a.category,original_i_auroc_pct=f0,
                 original_p_auroc_pct=100*roc_auc_score(np.asarray(masks).ravel(),np.asarray(maps).ravel()),
                 original_aupro_pct=100*calculate_au_pro(masks,maps)[0],f2_i_auroc_pct=f2,f2_delta_pp=f2-f0,
                 n_validation=len(val),n_test=len(data),rgb_bank_rows=len(method.patch_rgb_lib),
                 xyz_bank_rows=len(method.patch_xyz_lib))
    with (out/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,metrics.keys());writer.writeheader();writer.writerow(metrics)
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    (out/"SUCCESS").write_text(json.dumps(dict(configuration_sha256=cfg_hash,files=files))+"\n")


if __name__=="__main__":
    main()
