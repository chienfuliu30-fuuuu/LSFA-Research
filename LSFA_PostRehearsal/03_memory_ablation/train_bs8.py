"""Run the original controlled training with the common batch size changed to 8."""
import argparse
import json
import os
from pathlib import Path

from run_ablation import HERE, WORKSPACE, load_config, train
from verify_training import sha256


def verify(variant, output, cfg):
    config = output / "configuration.json"
    saved = json.loads(config.read_text())
    if (saved["variant"], saved["common"], saved["switches"]) != (
            variant, cfg["common"], cfg["variants"][variant]):
        raise ValueError("BS8 configuration differs")
    if (output / "SUCCESS").read_text().strip() != sha256(config):
        raise ValueError("Configuration checksum differs")
    for relative, expected in saved["source_sha256"].items():
        if sha256(WORKSPACE / relative) != expected:
            raise ValueError(f"Source differs: {relative}")
    checksum, name = (output / "checkpoint.sha256").read_text().split()
    if name != "final_checkpoint.pkl" or sha256(output / name) != checksum:
        raise ValueError("Checkpoint checksum differs")


def main():
    cfg = load_config()
    cfg["common"]["batch_size"] = 8
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=cfg["variants"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.variant, args.output, cfg)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("LSFA_DATASET_ROOT", str(WORKSPACE / "datasets/mvtec3d_preprocessed"))
    train(args.variant, args.output.resolve(), cfg)
    verify(args.variant, args.output, cfg)


if __name__ == "__main__":
    main()
