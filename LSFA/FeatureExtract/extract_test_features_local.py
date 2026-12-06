import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from argparse import Namespace
from m3dm_runner import M3DM

parser = argparse.ArgumentParser()
parser.add_argument(
    "--classname",
    type=int,
    required=True,
    choices=range(10)
)
parser.add_argument("--seed", type=int, default=0)
cli = parser.parse_args()

classes = [
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire"
]

class_name = classes[cli.classname]

random.seed(cli.seed)
np.random.seed(cli.seed)
torch.manual_seed(cli.seed)
torch.cuda.manual_seed_all(cli.seed)

root = Path.home() / (
    "workspace/datasets/mvtec3d_preprocessed"
)

test_dir = root / class_name / "test"

tiff_files = sorted(test_dir.glob("*/xyz/*.tiff"))

assert tiff_files, f"No test data: {test_dir}"

args = Namespace(
    method_name="DINO+Point_MAE",
    memory_bank="multiple",
    rgb_backbone_name="vit_base_patch8_224_dino",
    xyz_backbone_name="Point_MAE",
    fusion_module_path="checkpoints/fusion_checkpoint.pth",
    classname=cli.classname,
    epoch=0,
    caption="paper_reproduction",
    max_sample=len(tiff_files)-1,
    save_feature=False,
    group_size=128,
    num_group=1024,
    extract_only=True
)

print("Class:", class_name)
print("Expected test samples:", len(tiff_files))

runner = M3DM(args)

for method in runner.methods.values():
    method.eval()

torch.cuda.reset_peak_memory_stats()
start = time.time()

with torch.no_grad():
    runner.evaluate(class_name)

torch.cuda.synchronize()

expected = [
    p.with_name(p.stem + "pointfull.pth")
    for p in tiff_files
]

missing = [
    p for p in expected
    if not p.is_file() or p.stat().st_size == 0
]

print("\n===== Extraction Summary =====")
print("Class:", class_name)
print("Expected:", len(expected))
print("Completed:", len(expected)-len(missing))
print("Missing:", len(missing))

print(
    "Peak GPU Memory (MiB):",
    torch.cuda.max_memory_allocated()/1024**2
)

print("Elapsed time (sec):", time.time()-start)

for p in missing[:10]:
    print("Missing file:", p)

assert not missing

print("Test Feature Extraction: SUCCESS")
