"""Check the existing Step 7 environment without initializing CUDA."""
import importlib.util
from pathlib import Path
import shutil
import sys

import torch

from audit_step6 import ROOT, WORK, verify


def main():
    if sys.version_info[:2] != (3, 10) or torch.__version__ != "2.1.2+cu118" or torch.version.cuda != "11.8":
        raise SystemExit("Expected Python 3.10 and PyTorch 2.1.2+cu118 (CUDA 11.8).")
    modules = ("knn_cuda", "pointnet2_ops", "timm", "torchvision", "numpy", "pandas", "sklearn", "scipy")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit("Missing modules: " + ", ".join(missing))
    if shutil.which("nvcc") is None:
        raise SystemExit("The launcher cannot find the existing nvcc on PATH.")
    if not (WORK / "datasets/mvtec3d_preprocessed").is_dir():
        raise SystemExit("Dataset directory is missing.")
    verify()
    free = shutil.disk_usage(ROOT).free / 2**30
    print(f"PASS: Python 3.10, PyTorch {torch.__version__}, toolkit path, dependencies, dataset and LOSS5 provenance.")
    print(f"Available workspace storage: {free:.1f} GiB.")


if __name__ == "__main__":
    main()
