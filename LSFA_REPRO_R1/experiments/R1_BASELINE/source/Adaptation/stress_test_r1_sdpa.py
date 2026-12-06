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

# Replace only the Adapter Block for this test.
import fusion_pretrain as r1

from models.models_r1_sdpa import Block as SDPABlock

r1.Block = SDPABlock

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

print("[Attention] R1 SDPA")
print("[CLC] Original Dense")
print("[IFC] Original Dense")
print("[Queue] Original List")

model = FeatureFusionBlock().cuda()

assert isinstance(model.rgb_mlp, torch.nn.Sequential)
assert isinstance(model.xyz_mlp, torch.nn.Sequential)

assert len(model.rgb_mlp) == 1
assert len(model.xyz_mlp) == 1

assert isinstance(model.rgb_mlp[0], SDPABlock)
assert isinstance(model.xyz_mlp[0], SDPABlock)

print("RGB Adapter Block:", type(model.rgb_mlp[0]))
print("XYZ Adapter Block:", type(model.xyz_mlp[0]))

print("RGB Attention:", type(model.rgb_mlp[0].attn))
print("XYZ Attention:", type(model.xyz_mlp[0].attn))

assert type(model.rgb_mlp[0].attn).__module__ == SDPABlock.__module__
assert type(model.xyz_mlp[0].attn).__module__ == SDPABlock.__module__

print("SDPA ADAPTER VERIFICATION SUCCESS")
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

    valid_counts = torch.all(
        xyz != 0, dim=-1
    ).sum(dim=1)

    print("Valid patches:", valid_counts.tolist())
    print("Total valid patches:", valid_counts.sum().item())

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

    if name == "FULL_BANK":

        before = model.rgb_head.weight.detach().clone()

        scaler.step(optimizer)
        scaler.update()

        delta = (
            model.rgb_head.weight.detach() - before
        ).abs().max().item()

        print("Parameter update max delta:", delta)
        assert delta > 0

        print("OPTIMIZER UPDATE SUCCESS")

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



def expand_queue(queue, capacity):

    assert len(queue) > 0

    original = list(queue)

    repeats = (
        capacity + len(original) - 1
    ) // len(original)

    queue[:] = (original * repeats)[:capacity]

    assert len(queue) == capacity


print("\n===== PREPARE FULL BANK =====")

assert model.banksize == 60000

for cls in range(args.batch_size):

    expand_queue(
        model.queue_rgb[cls], 60000
    )

    expand_queue(
        model.queue_point[cls], 60000
    )

    expand_queue(
        model.queue_rgb_global[cls], 100
    )

    expand_queue(
        model.queue_point_global[cls], 100
    )

    print(
        "Class:", cls,
        "RGB:", len(model.queue_rgb[cls]),
        "XYZ:", len(model.queue_point[cls]),
        "Global RGB:", len(model.queue_rgb_global[cls]),
        "Global XYZ:", len(model.queue_point_global[cls]),
        "RGB dtype:", model.queue_rgb[cls][0].dtype,
        "XYZ dtype:", model.queue_point[cls][0].dtype
    )


# Activate IFC only inside the diagnostic process.
model.start_iteration = 1

run_batch(
    "FULL_BANK",
    [
        indices[c][1]
        for c in range(args.batch_size)
    ]
)

print("\nALL R1 FULL-BANK TESTS PASSED")
