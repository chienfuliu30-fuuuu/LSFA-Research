import argparse
import random

import numpy as np
import torch

from torch.utils.data import default_collate

from data.mvtec3d import MVTec3DTrainFeaturesALL

from fusion_pretrain import (
    FeatureFusionBlock,
    Model
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--batch-size",
    type=int,
    default=2,
    choices=[2, 4, 8]
)

parser.add_argument(
    "--warmup-only",
    action="store_true"
)

args = parser.parse_args()

# Deterministic seeds for this diagnostic test only.
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

assert torch.cuda.is_available()

device = torch.device("cuda")

dataset = MVTec3DTrainFeaturesALL(
    class_name="bagel",
    img_size=224
)

indices = {
    cls: [
        i for i, label in enumerate(dataset.classlabels)
        if int(label) == cls
    ]
    for cls in range(10)
}

model = FeatureFusionBlock().cuda()
model.train()

backbone = Model().cuda()
backbone.eval()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0003,
    betas=(0.9, 0.95)
)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


def run_batch(name, batch_indices):

    print(f"\n===== {name} =====")

    optimizer.zero_grad()

    torch.cuda.reset_peak_memory_stats()

    samples, _ = default_collate([
        dataset[i] for i in batch_indices
    ])

    imgs = samples[0].cuda()

    classlabels = samples[1]

    xyz = samples[2].cuda()
    rgb = samples[3].cuda()

    regions = samples[4]

    region_xyz1 = regions[0].cuda()
    region_xyz2 = regions[1].cuda()
    region_rgb1 = regions[2].cuda()
    region_rgb2 = regions[3].cuda()

    print("Class labels:", classlabels.tolist())
    print("XYZ shape:", tuple(xyz.shape))
    print("RGB shape:", tuple(rgb.shape))

    active = [
        int(cls)
        for cls in classlabels
        if model.start_iteration <= 1
        and len(model.queue_rgb[int(cls)])
        >= model.banksize - 100
    ]

    print("Expected active IFC samples:", len(active))

    with torch.no_grad():

        rotate = backbone(regions[4].cuda())

        # Preserve the original released implementation.
        rotate = rotate.reshape(
            rotate.shape[0],
            -1,
            rotate.shape[1]
        )

    with torch.cuda.amp.autocast():

        loss = model(
            xyz,
            region_xyz1,
            region_xyz2,
            rgb,
            region_rgb1,
            region_rgb2,
            rotate,
            imgs,
            0,
            classlabels
        )

    assert torch.isfinite(loss).item()

    print("Loss:", loss.item())

    # Smoke test only: check unscaled gradients.
    scaler = torch.cuda.amp.GradScaler(
        init_scale=1024.0
    )

    scaler.scale(loss.float() / 16).backward()

    scaler.unscale_(optimizer)

    grads = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    assert len(grads) > 0

    assert all(
        torch.isfinite(g).all().item()
        for g in grads
    )

    print("Finite gradient tensors:", len(grads))

    torch.cuda.synchronize()

    print(
        "Peak allocated MiB:",
        torch.cuda.max_memory_allocated() / 1024**2
    )

    print(
        "Peak reserved MiB:",
        torch.cuda.max_memory_reserved() / 1024**2
    )

    print(
        "RGB queue sizes:",
        [len(q) for q in model.queue_rgb]
    )

    optimizer.zero_grad()

    print(name, "SUCCESS")


# Test 1: original warm-up.
run_batch(
    "WARMUP",
    [indices[c][0] for c in range(args.batch_size)]
)

if not args.warmup_only:

    assert args.batch_size == 2

    # Artificially reduce the activation threshold
    # ONLY for the smoke test.
    model.banksize = 3136
    model.start_iteration = 1

    # One previously seen category + one unseen category.
    run_batch(
        "IFC_SINGLE_ACTIVE",
        [indices[0][1], indices[2][0]]
    )

    # Two previously seen categories.
    run_batch(
        "IFC_TWO_ACTIVE",
        [indices[0][2], indices[1][1]]
    )

print("\nALL R1 DENSE SMOKE TESTS PASSED")
