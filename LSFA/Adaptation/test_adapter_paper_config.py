import argparse
import random
import time

import numpy as np
import torch

from torch.utils.data import DataLoader
from fusion_pretrain import FeatureFusionBlock, Model
from data.mvtec3d import MVTec3DTrainFeaturesALL


parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["warmup", "global"],
    default="warmup"
)

parser.add_argument(
    "--batch_size",
    type=int,
    default=1
)

args = parser.parse_args()

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

dataset = MVTec3DTrainFeaturesALL(
    class_name="bagel",
    img_size=224
)

loader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

samples, labels = next(iter(loader))

imgs = samples[0].cuda()
classlabels = samples[1]
xyz = samples[2].cuda()
rgb = samples[3].cuda()

rxyz1, rxyz2, rrgb1, rrgb2, rotate = [
    x.cuda() for x in samples[4]
]

model = FeatureFusionBlock().cuda()
model.train()

backbone = Model().cuda()
backbone.eval()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.002,
    betas=(0.9, 0.95)
)

with torch.no_grad():
    rotate_map = backbone(rotate)

    rotate_feat = (
        rotate_map.flatten(2)
        .transpose(1, 2)
        .contiguous()
    )

print("\n===== Test Configuration =====")

print("Mode:", args.mode)
print("Batch size:", args.batch_size)
print("RGB:", rgb.shape)
print("XYZ:", xyz.shape)
print("Rotation:", rotate_feat.shape)

print(
    "Valid patches:",
    torch.all(xyz != 0, dim=-1).sum().item()
)

def forward():
    return model(
        xyz,
        rxyz1,
        rxyz2,
        rgb,
        rrgb1,
        rrgb2,
        rotate_feat,
        imgs,
        0,
        classlabels
    )

if args.mode == "global":

    # Small bank for functional testing only
    model.banksize = 60000

    # Populate a full-size bank using real extracted features.
    with torch.no_grad(), torch.cuda.amp.autocast():
        forward()

        for queue in (
            model.queue_rgb[0],
            model.queue_point[0]
        ):
            assert len(queue) > 0
            original = list(queue)
            repeats = (60000 + len(original) - 1) // len(original)
            queue[:] = (original * repeats)[:60000]

    model.start_iteration = 1

    print("\n===== Bank Before Global Test =====")

    print("RGB bank:", len(model.queue_rgb[0]))
    print("XYZ bank:", len(model.queue_point[0]))

    print(
        "RGB global bank:",
        len(model.queue_rgb_global[0])
    )

    print(
        "XYZ global bank:",
        len(model.queue_point_global[0])
    )

    assert len(model.queue_rgb[0]) >= model.banksize - 100
    assert len(model.queue_point[0]) > 0
    assert len(model.queue_rgb_global[0]) > 0
    assert len(model.queue_point_global[0]) > 0

torch.cuda.synchronize()
print("Preparation peak allocated (MiB):", torch.cuda.max_memory_allocated() / 1024**2)
print("Preparation peak reserved (MiB):", torch.cuda.max_memory_reserved() / 1024**2)
torch.cuda.reset_peak_memory_stats()

optimizer.zero_grad(set_to_none=True)

start = time.time()

scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    loss = forward()

for name, value in model.last_loss_components.items():
    print(name, float(value))

if args.mode == "global":
    assert model.last_loss_components["memory_active_samples"] == args.batch_size

torch.cuda.synchronize()

print("\n===== Forward Result =====")

print("Loss:", loss.item())

assert torch.isfinite(loss).item()

print("Finite loss: True")

print(
    "Forward peak memory (MiB):",
    torch.cuda.max_memory_allocated() / 1024**2
)

scaler.scale(loss).backward()
scaler.unscale_(optimizer)

torch.cuda.synchronize()

grads = [
    p.grad
    for p in model.parameters()
    if p.grad is not None
]

assert len(grads) > 0

assert all(
    torch.isfinite(g).all().item()
    for g in grads
)

print("\n===== Backward Result =====")

print("Gradient tensors:", len(grads))
print("Finite gradients: True")

print(
    "Gradient norm:",
    torch.stack([
        g.detach().float().norm()
        for g in grads
    ]).norm().item()
)

before = model.rgb_head.weight.detach().clone()

scaler.step(optimizer)
scaler.update()

torch.cuda.synchronize()

changed = not torch.equal(
    before,
    model.rgb_head.weight.detach()
)

assert changed

print("\n===== Training Result =====")

print("RGB head updated:", changed)

print(
    "Peak GPU memory (MiB):",
    torch.cuda.max_memory_allocated() / 1024**2
)

print("Peak reserved memory (MiB):", torch.cuda.max_memory_reserved() / 1024**2)
print("Elapsed time (sec):", time.time() - start)

print("Start iteration:", model.start_iteration)

for i in range(10):

    assert len(model.queue_rgb[i]) <= model.banksize
    assert len(model.queue_point[i]) <= model.banksize

    assert len(model.queue_rgb_global[i]) <= 100
    assert len(model.queue_point_global[i]) <= 100

print("RGB bank:", len(model.queue_rgb[0]))
print("XYZ bank:", len(model.queue_point[0]))

print("FIFO capacity check: PASS")

print("\nAdapter Test: SUCCESS")
