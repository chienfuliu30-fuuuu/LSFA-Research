"""Warm-start LOSS3 for a controlled four-class development run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
STEP6 = ROOT.parent / "05_v6_joint"
STEP7 = ROOT.parent / "06_loss_ablation"
sys.path.insert(0, str(STEP6))
sys.path.insert(0, str(STEP7))
import joint
from loss_model import attach, FLAGS
import torch

PROTOCOL = json.loads((ROOT / "configuration.json").read_text())


class DevelopmentSampler(torch.utils.data.Sampler):
    def __init__(self, indices, seed):
        self.indices = indices
        self.seed = seed
        self.epoch = 0
        self.count = len(indices) // 16 * 16

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.indices), generator=rng).tolist()
        return iter([self.indices[i] for i in order[:self.count]])


def verified_parent():
    root = STEP7 / "training" / PROTOCOL["parent"]
    checkpoint = root / "final_checkpoint.pkl"
    marker = json.loads((root / "SUCCESS").read_text())
    if marker["adapter_sha256"] != PROTOCOL["parent_checkpoint_sha256"] or joint.digest(checkpoint) != marker["adapter_sha256"]:
        raise ValueError("Parent checkpoint hash differs")
    if joint.digest(root / "configuration.json") != marker["configuration_sha256"]:
        raise ValueError("Parent configuration hash differs")
    return checkpoint, marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, choices=PROTOCOL["learning_rates"], default=.0001)
    parser.add_argument("--epochs", type=int, choices=PROTOCOL["epochs"], default=2)
    parser.add_argument("--all-classes", action="store_true", help="Final training after development selection")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    weight, marker = verified_parent()
    dataset, labels = joint.training_data()
    classes = joint.mvtec3d.mvtec3d_classes()
    categories = classes if args.all_classes else PROTOCOL["development_categories"]
    wanted = {classes.index(c) for c in categories}
    indices = [i for i, label in enumerate(labels) if label in wanted]
    sampler = DevelopmentSampler(indices, PROTOCOL["seed"])
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        order = list(sampler)
        assert len(order) == len(set(order)) == len(sampler)
        assert {labels[i] for i in order} == wanted
    print(f"Development: {len(indices)} eligible IDs, {len(sampler)} visits/epoch, {len(sampler)//16} iterations/epoch; LR={args.lr}, epochs={args.epochs}", flush=True)
    if args.check_only:
        return
    output = ROOT / ("final_training" if args.all_classes else "training") / f"lr{args.lr:g}_ep{args.epochs}"
    base_adapter = joint.adapter

    def create(queue_dir):
        model, v6 = base_adapter(queue_dir)
        model.load_state_dict(torch.load(weight, map_location="cpu"), strict=True)
        attach(model, PROTOCOL["parent"], v6.nearest_distance)
        return model, v6

    def sampler_factory(dataset, *, num_replicas, rank, seed, shuffle):
        assert num_replicas == 1 and rank == 0 and shuffle
        return DevelopmentSampler(indices, seed)

    joint.adapter = create
    joint.torch.utils.data.DistributedSampler = sampler_factory
    joint.CFG = dict(joint.CFG, lr=args.lr, pilot_epochs=args.epochs,
                     training_profile="finetune-final" if args.all_classes else "finetune-development", loss_variant=PROTOCOL["parent"],
                     loss_flags=sorted(FLAGS[PROTOCOL["parent"]]),
                     parent_checkpoint_sha256=marker["adapter_sha256"],
                     parent_configuration_sha256=marker["configuration_sha256"],
                     development_categories=categories,
                     development_ids_sha256=hashlib.sha256(json.dumps(
                         [(labels[i], Path(dataset.img_paths[i][0]).stem) for i in indices]).encode()).hexdigest(),
                     finetuning_source_sha256={p.name:joint.digest(p) for p in
                         (Path(__file__), ROOT/"configuration.json", STEP7/"loss_model.py", STEP7/"configurations.json")})
    joint.pilot(output)


if __name__ == "__main__":
    main()
