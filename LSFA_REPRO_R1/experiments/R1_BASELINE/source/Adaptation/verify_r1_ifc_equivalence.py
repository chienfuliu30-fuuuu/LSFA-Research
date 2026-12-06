import gc
import os
import random

import numpy as np
import torch

from torch.utils.data import default_collate

import fusion_pretrain_r1_ifc as r1

from models.models import Block as DenseBlock
from models.models_r1_sdpa import Block as SDPABlock
from data.mvtec3d import MVTec3DTrainFeaturesALL

SEED = 0

AMP_SCALE = float(
    os.environ.get("R1_TEST_AMP_SCALE", "65536")
)

print("AMP Initial Scale:", AMP_SCALE)
print("Effective Loss Scale:", AMP_SCALE / 16)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)

torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

device = torch.device("cuda")

dataset = MVTec3DTrainFeaturesALL(
    class_name="bagel",
    img_size=224
)

indices = {
    c: [
        i for i, label in enumerate(dataset.classlabels)
        if int(label) == c
    ]
    for c in range(10)
}

# Use two categories for controlled comparison.
backbone = r1.Model().cuda().eval()


def load_batch(ids):

    samples, _ = default_collate(
        [dataset[i] for i in ids]
    )

    img, labels, xyz, rgb, regions = samples

    with torch.no_grad():

        rotate = backbone(regions[4].cuda())

        # Preserve original released mapping.
        rotate = rotate.reshape(
            rotate.shape[0],
            -1,
            rotate.shape[1]
        )

    return (
        xyz.cuda(),
        regions[0].cuda(),
        regions[1].cuda(),
        rgb.cuda(),
        regions[2].cuda(),
        regions[3].cuda(),
        rotate,
        img.cuda(),
        0,
        labels
    )


warmup_batch = load_batch([
    indices[0][0],
    indices[1][0]
])

test_batch = load_batch([
    indices[0][1],
    indices[1][1]
])

del backbone
gc.collect()
torch.cuda.empty_cache()

# Build shared initial model weights.
r1.Block = SDPABlock

model = r1.FeatureFusionBlock().cuda().train()

initial_state = {
    k: v.detach().cpu().clone()
    for k, v in model.state_dict().items()
}

# Produce one shared memory bank.
with torch.no_grad():
    with torch.cuda.amp.autocast():
        warmup_loss = model(*warmup_batch)

assert torch.isfinite(warmup_loss)

queue_names = [
    "queue_rgb",
    "queue_point",
    "queue_rgb_global",
    "queue_point_global"
]

shared_queues = {}


def expand_queue(queue, capacity):

    assert len(queue) > 0

    repeats = (
        capacity + len(queue) - 1
    ) // len(queue)

    return (list(queue) * repeats)[:capacity]


for name in queue_names:

    capacity = 100 if "global" in name else 60000

    queues = getattr(model, name)

    shared_queues[name] = [
        expand_queue(q, capacity) if len(q) else []
        for q in queues
    ]

del model, warmup_batch, warmup_loss

gc.collect()
torch.cuda.empty_cache()

cpu_rng = torch.get_rng_state()
cuda_rng = torch.cuda.get_rng_state()


def run_model(name, block, full_bank):

    r1.Block = SDPABlock

    r1.LOCAL_IFC_CHECKPOINT = (
        block is SDPABlock
    )

    print(
        "IFC Checkpoint:",
        r1.LOCAL_IFC_CHECKPOINT
    )

    model = r1.FeatureFusionBlock().cuda().train()

    model.load_state_dict(
        initial_state,
        strict=True
    )

    if full_bank:

        for queue_name in queue_names:

            setattr(
                model,
                queue_name,
                [
                    list(q)
                    for q in shared_queues[queue_name]
                ]
            )

        model.start_iteration = 1

        assert len(model.queue_rgb[0]) == 60000
        assert len(model.queue_rgb[1]) == 60000

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95)
    )

    scaler = torch.cuda.amp.GradScaler(
        init_scale=AMP_SCALE
    )

    # Restore identical RNG states after initialization.
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(cuda_rng)

    optimizer.zero_grad()

    torch.cuda.reset_peak_memory_stats()

    with torch.cuda.amp.autocast():

        loss = model(*test_batch)

    assert torch.isfinite(loss).item()

    loss_value = loss.item()

    scaler.scale(loss.float() / 16).backward()

    scaler.unscale_(optimizer)

    gradients = {
        k: p.grad.detach().float().cpu().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }

    assert len(gradients) == 26

    assert all(
        torch.isfinite(g).all().item()
        for g in gradients.values()
    )

    scaler.step(optimizer)
    scaler.update()

    updates = {
        k: p.detach().float().cpu() - initial_state[k]
        for k, p in model.named_parameters()
        if k in gradients
    }

    queue_sizes = {
        k: [len(q) for q in getattr(model, k)]
        for k in queue_names
    }

    torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated() / 1024**2

    print(f"\n===== {name} =====")
    print("Loss:", loss_value)
    print("Gradient tensors:", len(gradients))
    print("Peak allocated MiB:", peak)
    print("Queue sizes:", queue_sizes)

    del model, optimizer, scaler, loss

    gc.collect()
    torch.cuda.empty_cache()

    return loss_value, gradients, updates, queue_sizes, peak


def relative_error(a, b):

    a = a.detach().double().reshape(-1)
    b = b.detach().double().reshape(-1)

    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(a).clamp_min(1e-30)
    ).item()


def cosine_similarity_fp64(a, b):

    a = a.detach().double().reshape(-1)
    b = b.detach().double().reshape(-1)

    numerator = torch.dot(a, b)

    denominator = (
        torch.linalg.vector_norm(a)
        * torch.linalg.vector_norm(b)
    )

    assert denominator.item() > 0

    result = (numerator / denominator).item()

    assert -1.0000000001 <= result <= 1.0000000001

    return result


def compare(full_bank):

    stage = "FULL_BANK" if full_bank else "WARMUP"

    dense = run_model(
        f"DENSE_IFC_{stage}",
        DenseBlock,
        full_bank
    )

    sdpa = run_model(
        f"CHECKPOINT_IFC_{stage}",
        SDPABlock,
        full_bank
    )

    loss_error = abs(dense[0] - sdpa[0]) / max(
        abs(dense[0]), 1e-12
    )

    assert dense[1].keys() == sdpa[1].keys()
    assert dense[2].keys() == sdpa[2].keys()

    g_dense = torch.cat([
        g.flatten() for g in dense[1].values()
    ])

    g_sdpa = torch.cat([
        g.flatten() for g in sdpa[1].values()
    ])

    grad_error = relative_error(
        g_dense, g_sdpa
    )

    cosine = cosine_similarity_fp64(
        g_dense,
        g_sdpa
    )

    update_dense = torch.cat([
        g.flatten() for g in dense[2].values()
    ])

    update_sdpa = torch.cat([
        g.flatten() for g in sdpa[2].values()
    ])

    update_error = relative_error(
        update_dense,
        update_sdpa
    )

    assert update_dense.norm().item() > 0
    assert update_sdpa.norm().item() > 0

    assert dense[3] == sdpa[3], "Queue size mismatch"

    print(f"\n===== {stage} COMPARISON =====")

    print(f"Loss relative error: {loss_error * 100:.8f}%")
    print(f"Gradient relative error: {grad_error * 100:.8f}%")
    print(f"Gradient cosine similarity: {cosine:.8f}")
    print(f"Update relative error: {update_error * 100:.8f}%")
    print("Queue sizes identical: True")

    print(
        "Memory reduction:",
        100 * (1 - sdpa[4] / dense[4]),
        "%"
    )

    print("\nPer-parameter gradient errors:")

    for key in dense[1]:

        error = relative_error(
            dense[1][key],
            sdpa[1][key]
        )

        print(f"{key}: {error * 100:.6f}%")

    print("\nQKV Gradient Diagnostics:")

    for modal in ["xyz", "rgb"]:

        key = f"{modal}_mlp.0.attn.qkv.weight"

        gd = dense[1][key]
        gs = sdpa[1][key]

        dense_parts = gd.chunk(3, dim=0)
        sdpa_parts = gs.chunk(3, dim=0)

        for part, a, b in zip(
            ["Q", "K", "V"],
            dense_parts,
            sdpa_parts
        ):

            error = relative_error(a, b)

            zero_dense = (
                (a == 0).double().mean().item()
            )

            zero_sdpa = (
                (b == 0).double().mean().item()
            )

            print(
                f"{modal.upper()} {part}: "
                f"Error={error * 100:.6f}%, "
                f"DenseNorm={a.double().norm().item():.8e}, "
                f"SDPANorm={b.double().norm().item():.8e}, "
                f"DenseZero={zero_dense * 100:.6f}%, "
                f"SDPAZero={zero_sdpa * 100:.6f}%"
            )

    print(
        "Update cosine similarity:",
        cosine_similarity_fp64(
            update_dense,
            update_sdpa
        )
    )

    # Proposed diagnostic thresholds.
    passed = (
        loss_error <= 0.001
        and grad_error <= 0.02
        and cosine >= 0.999
        and update_error <= 0.001
    )

    print("DIAGNOSTIC PASS:", passed)

    return passed


warmup_pass = compare(False)
fullbank_pass = compare(True)

assert warmup_pass and fullbank_pass

print("\nALL R1 IFC EQUIVALENCE TESTS PASSED")
