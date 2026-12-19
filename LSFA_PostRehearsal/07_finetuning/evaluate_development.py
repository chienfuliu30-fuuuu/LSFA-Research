"""Rebuild the original PatchCore bank and score only Normal Validation samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
PATCH = WORK / "LSFA/PatchCore"
sys.path.insert(0, str(PATCH))
from development_score import CATEGORIES, score


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    p.add_argument("category",choices=CATEGORIES)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    training, output = a.training.resolve(), a.output.resolve()
    marker = json.loads((training/"SUCCESS").read_text())
    weight = training/"final_checkpoint.pkl"
    assert sha(weight)==marker["adapter_sha256"] and sha(training/"configuration.json")==marker["configuration_sha256"]
    config = dict(category=a.category, checkpoint_sha256=marker["adapter_sha256"],
                  training_configuration_sha256=marker["configuration_sha256"],
                  source_sha256={p.relative_to(WORK).as_posix():sha(p) for p in
                                  (Path(__file__).resolve(),ROOT/"development_score.py",
                                   PATCH/"evaluate_v6_calibration.py",PATCH/"m3dm_runner.py",
                                   PATCH/"feature_extractors/features_double_lib.py",PATCH/"score_calibration.py")})
    digest = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if (output/"SUCCESS").exists():
        saved=json.loads((output/"SUCCESS").read_text())
        assert saved["configuration_sha256"]==digest
        assert sha(output/"validation_scores.csv")==saved["scores_sha256"]
        print(f"Verified {a.category}; skipped.")
        return
    output.mkdir(parents=True,exist_ok=True)
    (output/"configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    os.chdir(PATCH)
    from evaluate_v6_calibration import M3DM,check_inference_mode,get_validation_loader,extract_scores,CLASSES
    settings=argparse.Namespace(method_name="DINO+Point_MAE",memory_bank="multiple",
         rgb_backbone_name="vit_base_patch8_224_dino",xyz_backbone_name="Point_MAE",
         fusion_module_path="checkpoints/checkpoint-0.pth",group_size=128,num_group=1024,
         classname=CLASSES.index(a.category),epoch=1,max_sample=400,save_feature=False,
         disable_adapter=False,independent_norm=False,independent_coreset=False,
         weightpath=str(weight),modality="xyz",caption="v6_joint",accfile=str(output/"acc.txt"),
         score_diagnostics=str(output))
    runner=M3DM(settings)
    runner.fit(a.category)
    method=runner.methods[settings.method_name]
    check_inference_mode(method)
    val=extract_scores(method,get_validation_loader(a.category),"validation")
    score(val)
    val.to_csv(output/"validation_scores.csv",index=False)
    (output/"SUCCESS").write_text(json.dumps(dict(configuration_sha256=digest,scores_sha256=sha(output/"validation_scores.csv")))+"\n")


if __name__=="__main__":
    main()
