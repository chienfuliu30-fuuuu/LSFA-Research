import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from m3dm_runner import M3DM


CLASSES = [
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire",
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--classname",
        type=int,
        choices=range(10),
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    cli = parser.parse_args()

    classname = CLASSES[cli.classname]

    root = (
        Path.home()
        / "workspace/datasets/mvtec3d_preprocessed"
        / classname
        / "train/good/xyz"
    )

    tiff_files = sorted(root.glob("*.tiff"))

    assert len(tiff_files) > 0, "No training data found"

    args = argparse.Namespace(
        method_name="DINO+Point_MAE",
        memory_bank="multiple",
        rgb_backbone_name="vit_base_patch8_224_dino",
        xyz_backbone_name="Point_MAE",
        fusion_module_path="checkpoints/fusion_checkpoint.pth",
        classname=cli.classname,
        epoch=0,
        caption="twobank_nofusionblock_rotate90extra",
        max_sample=len(tiff_files) - 1,
        save_feature=False,
        group_size=128,
        num_group=1024,
        extract_only=True
    )

    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)

    print("Class:", classname)
    print("Training images:", len(tiff_files))
    print("GPU:", torch.cuda.get_device_name(0))

    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    model = M3DM(args)

    for method in model.methods.values():

        method.eval()

        assert method.classname == classname

        assert not method.deep_feature_extractor.training

        print("Loaded class:", method.classname)

        for name, buffer in (
            method.deep_feature_extractor
            .xyz_backbone.named_buffers()
        ):
            if "num_batches_tracked" in name:
                print(name, buffer.item())

    with torch.no_grad():
        model.fit(classname)

    torch.cuda.synchronize()

    elapsed = time.time() - start

    missing = []

    total_bytes = 0

    for p in tiff_files:

        feature = p.with_name(
            p.stem + "pointfull.pth"
        )

        if not feature.is_file() or feature.stat().st_size == 0:
            missing.append(str(feature))
        else:
            total_bytes += feature.stat().st_size

    print("\n===== Extraction Summary =====")

    print("Class:", classname)
    print("Expected files:", len(tiff_files))
    print("Missing files:", len(missing))
    print("Elapsed time (sec):", elapsed)

    print(
        "Peak GPU memory (MiB):",
        torch.cuda.max_memory_allocated() / 1024**2
    )

    print(
        "Total feature size (GiB):",
        total_bytes / 1024**3
    )

    if missing:
        print("Missing examples:", missing[:10])
        raise RuntimeError("Incomplete feature extraction")

    print("Feature Extraction: SUCCESS")


if __name__ == "__main__":
    main()
