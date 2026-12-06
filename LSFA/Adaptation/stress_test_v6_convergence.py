import torch
import numpy as np

from fusion_pretrain_v6 import FeatureFusionBlock

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

torch.manual_seed(0)
np.random.seed(0)

device = "cuda"
bs = 16
n = 3136

model = FeatureFusionBlock().cuda()
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0003,
    betas=(0.9, 0.95),
    weight_decay=0.01
)

scaler = torch.cuda.amp.GradScaler()

print("===== Fill Memory Bank =====")

for queue in [
    model.queue_rgb[0],
    model.queue_point[0],
    model.queue_rgb_global[0],
    model.queue_point_global[0]
]:
    for start in range(0, queue.capacity, 4096):

        count = min(
            4096, queue.capacity - start
        )

        queue.extend(
            torch.randn(count, queue.dim) * 0.1
        )

    print(
        "Queue:",
        queue.capacity,
        queue.dim,
        "Filled:",
        len(queue)
    )

model.start_iteration = 0

xyz = torch.randn(bs, n, 1152, device=device)
rgb = torch.randn(bs, n + 1, 768, device=device)
rot = torch.randn(bs, n, 768, device=device)
imgs = torch.randn(bs, 3, 224, 224, device=device)

labels = torch.zeros(bs, dtype=torch.long)

optimizer.zero_grad(set_to_none=True)

torch.cuda.reset_peak_memory_stats()

for step in range(2):

    xyz = torch.randn_like(xyz)
    rgb = torch.randn_like(rgb)
    rot = torch.randn_like(rot)
    imgs = torch.randn_like(imgs)


    print(f"\n===== Microbatch {step + 1} =====")

    with torch.cuda.amp.autocast():

        loss = model(
            xyz, xyz, xyz,
            rgb, rgb, rgb,
            rot, imgs, 0, labels
        )

    print("Loss:", loss.item())

    assert torch.isfinite(loss)

    scaler.scale(loss / 2).backward()

    torch.cuda.synchronize()

    for key, value in model.last_loss_components.items():
        print(key, float(value))

    print(
        "Peak allocated MiB:",
        torch.cuda.max_memory_allocated() / 1024**2
    )

    print(
        "Peak reserved MiB:",
        torch.cuda.max_memory_reserved() / 1024**2
    )

scaler.unscale_(optimizer)

grads = [
    p.grad for p in model.parameters()
    if p.grad is not None
]

assert len(grads) > 0

assert all(
    torch.isfinite(g).all().item()
    for g in grads
), "Non-finite gradient"

before = [
    p.detach().clone()
    for p in model.parameters()
    if p.grad is not None
]

scale_before = scaler.get_scale()

scaler.step(optimizer)
scaler.update()

after = [
    p.detach()
    for p in model.parameters()
    if p.grad is not None
]

changed = sum(
    not torch.equal(a, b)
    for a, b in zip(before, after)
)

print("AMP scale before:", scale_before)
print("AMP scale after:", scaler.get_scale())
print("Updated parameter tensors:", changed)

assert changed > 0, "Optimizer did not update parameters"

del before, after

print("\n===== FINAL RESULTS =====")
print("Batch size:", bs)
print("Gradient tensors:", len(grads))
print(
    "Peak allocated MiB:",
    torch.cuda.max_memory_allocated() / 1024**2
)
print(
    "Peak reserved MiB:",
    torch.cuda.max_memory_reserved() / 1024**2
)

print("V6 BS16 B2 Stress Test: SUCCESS")
