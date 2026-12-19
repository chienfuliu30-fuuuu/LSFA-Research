"""Joint training on the reconstructed V6 per-class retained sample IDs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import torch
import joint
from train_full import full_config

ROOT=joint.ROOT
NativeSampler=torch.utils.data.DistributedSampler


def build_plan(dataset, labels):
    # The archived V6 main never calls set_epoch on its per-class sampler.
    source=joint.V6/"experiments/v6_convergence/source_b2/fusion_pretrain_v6.py"
    text=source.read_text()
    assert "DistributedSampler(" in text and "sampler_train.set_epoch(" not in text
    assert "drop_last=True" in text and "shuffle=True" in text
    retained, records, budgets=[],[],[]
    for cls in range(10):
        indices=[i for i,label in enumerate(labels) if label==cls]
        subset=torch.utils.data.Subset(dataset,indices)
        sampler=NativeSampler(subset,num_replicas=1,rank=0,shuffle=True,seed=0)
        count=(len(indices)//16)*16
        kept=[indices[i] for i in list(sampler)[:count]]
        retained.extend(kept)
        category=joint.mvtec3d.mvtec3d_classes()[cls]
        logdir=joint.V6/"logs/v6_convergence"/category
        pointer=(joint.V6/"experiments/v6_convergence"/category/"tensorboard_path.txt").read_text().strip()
        log=logdir/Path(pointer).name/"training.log"
        if not log.is_file():
            candidates=list(logdir.glob("*/training.log"))
            if len(candidates)!=1:raise ValueError(f"Ambiguous historical log: {category}")
            log=candidates[0]
        source_log=log.read_text()
        # Scheduler and accumulation messages record windows, not successful AMP optimizer steps.
        steps=re.findall(r"\[LR Update\] Update=(\d+)/(\d+)",source_log)
        expected_updates=((count//16+1)//2)*20
        assert [int(i) for i,total in steps][-expected_updates:]==list(range(1,expected_updates+1))
        assert int(steps[-1][1])==expected_updates
        budgets.append(dict(category=category,dataset_count=len(indices),retained_per_epoch=count,
                            omitted_per_epoch=len(indices)-count,iterations_per_epoch=count//16,
                            logged_scheduler_windows_20_epochs=expected_updates,
                            successful_amp_steps="TBD"))
        for i in kept:
            rgb,xyz=dataset.img_paths[i]
            records.append(dict(category=category,sample_id=Path(rgb).stem,
                                rgb_path=Path(rgb).relative_to(joint.WORK).as_posix(),
                                xyz_path=Path(xyz).relative_to(joint.WORK).as_posix()))
    assert len(retained)==len(set(retained))==2576
    return retained,records,budgets


class ExposureSampler(torch.utils.data.Sampler):
    def __init__(self,indices,seed):
        self.indices=indices
        self.seed=seed
        self.epoch=0

    def set_epoch(self,epoch):
        self.epoch=epoch

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        rng=torch.Generator().manual_seed(self.seed+self.epoch)
        return iter([self.indices[i] for i in torch.randperm(len(self.indices),generator=rng).tolist()])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"matched_exposure_training")
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    dataset,labels=joint.training_data()
    indices,records,budgets=build_plan(dataset,labels)
    sampler=ExposureSampler(indices,0)
    order0=list(sampler);sampler.set_epoch(1);order1=list(sampler)
    assert set(order0)==set(order1)==set(indices) and order0!=order1
    assert Counter(labels[i] for i in order0)==Counter(labels[i] for i in order1)
    for name,data in (("matched_exposure_ids.csv",records),("matched_exposure_class_budget.csv",budgets)):
        joint.csv_rows(ROOT/name,data)
    source_hash=joint.digest(ROOT/"matched_exposure_ids.csv")
    print("Verified 2,576 reconstructed per-class retained IDs; mixed order changes per epoch.")
    if args.plan_only:return
    # Retain the original dataset object and map its complete index space through our sampler.
    def sampler_factory(dataset,*,num_replicas,rank,seed,shuffle):
        assert num_replicas==1 and rank==0 and shuffle
        return ExposureSampler(indices,seed)
    joint.torch.utils.data.DistributedSampler=sampler_factory
    joint.CFG=dict(full_config(joint.CFG),training_profile="full-20-matched-exposure",
                   matched_ids_sha256=source_hash,matched_sampler_sha256=joint.digest(Path(__file__)))
    joint.pilot(args.output.resolve())


if __name__=="__main__":
    main()
