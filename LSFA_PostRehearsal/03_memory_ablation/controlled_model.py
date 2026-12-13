"""Step 4 adapter with R2-C state layout and four independent component switches."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
R2C = WORKSPACE / "LSFA_REPRO_R1/Adaptation"
V6 = WORKSPACE / "LSFA/Adaptation"


def load_config():
    cfg = json.loads((HERE / "configurations.json").read_text())
    variants = cfg["variants"]
    names = tuple(f"MEM{i}" for i in range(6))
    if tuple(variants) != names or variants["MEM0"] != dict(
            attention="vanilla", clc="dense", ifc="dense", queue="list"):
        raise ValueError("Unexpected MEM0 baseline or variant order")
    for parent, child, change in zip(names, names[1:], (
            ("attention", "sdpa"), ("ifc", "checkpoint"), ("clc", "chunked"),
            ("ifc", "chunked"), ("queue", "disk"))):
        a, b = variants[parent], variants[child]
        if a.keys() != b.keys() or [(key, b[key]) for key in a if a[key] != b[key]] != [change]:
            raise ValueError(f"{parent} → {child} must change only {change}")
    return cfg


def write_configuration(output, variant, common, switches):
    sources = (
        HERE / "controlled_model.py", HERE / "run_ablation.py", HERE / "configurations.json",
        R2C / "fusion_pretrain_r1_ifc.py", R2C / "engine_fusion_pretrain_r2c.py",
        R2C / "models/models.py", R2C / "models/models_r1_sdpa.py", R2C / "data/mvtec3d.py",
        R2C / "utils/lr_sched.py", V6 / "chunked_clc.py", V6 / "ifc_distance_v5.py", V6 / "disk_queue.py",
    )
    config = dict(variant=variant, common=common, switches=switches,
                  source_sha256={str(p.relative_to(WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sources})
    serialized = json.dumps(config, indent=2, sort_keys=True) + "\n"
    (output / "configuration.json").write_text(serialized)
    return hashlib.sha256(serialized.encode()).hexdigest()


class ListQueue:
    """Bounded FIFO of feature rows with the same iteration order as DiskQueue."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = []

    def __len__(self):
        return len(self.rows)

    def extend(self, features):
        # Clone the retained rows so views cannot hold evicted storage alive.
        self.rows.extend(row.clone() for row in features.detach().cpu().float().unbind())
        del self.rows[:max(0, len(self.rows) - self.capacity)]

    def chunks(self, chunk_size=4096):
        for i in range(0, len(self.rows), chunk_size):
            yield torch.stack(self.rows[i:i + chunk_size])

    def flush(self):
        pass


def load_v6_functions():
    sys.path.insert(0, str(V6))
    try:
        from chunked_clc import chunked_contrastive_loss
        from disk_queue import DiskQueue
        from ifc_distance_v5 import nearest_distance
    finally:
        sys.path.remove(str(V6))
    return chunked_contrastive_loss, DiskQueue, nearest_distance


chunked_clc, OriginalDiskQueue, chunked_ifc = load_v6_functions()


class DiskQueue(OriginalDiskQueue):
    def chunks(self, chunk_size=4096):
        # Join physical spans at ring wrap to preserve the ListQueue's logical chunk boundaries.
        tail = None
        for rows in super().chunks(chunk_size):
            if tail is not None:
                rows = torch.cat((tail, rows))
            if len(rows) >= chunk_size:
                yield rows[:chunk_size]
                rows = rows[chunk_size:]
            tail = rows if len(rows) else None
        if tail is not None:
            yield tail


def dense_ifc(query, bank, use_checkpoint=False):
    def minimum(x, y):
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            distance = x.square().sum(dim=1, keepdim=True) + y.square().sum(dim=1).unsqueeze(0)
            distance.addmm_(x, y.T, beta=1, alpha=-2)
            return distance.clamp(min=1e-12, max=50).sqrt().min(dim=1).values

    matrix = torch.cat(list(bank.chunks()), dim=0).to(query.device)
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(minimum, query, matrix, use_reentrant=False, preserve_rng_state=False)
    return minimum(query, matrix)


def build_model(common, switches, queue_dir):
    sys.path.insert(0, str(R2C))
    import fusion_pretrain_r1_ifc as r2c
    from models.models_r1_sdpa import Block as SDPABlock
    from models.models import Block as VanillaBlock

    r2c.Block = {"vanilla": VanillaBlock, "sdpa": SDPABlock}[switches["attention"]]

    class ControlledAdapter(r2c.FeatureFusionBlock):
        def __init__(self):
            super().__init__()
            self.banksize = common["local_capacity"]
            self.start_iteration = common["ifc_warmup"]
            self.ifc_active = 0

            def queues(name, width, capacity):
                if switches["queue"] == "disk":
                    return [DiskQueue(queue_dir / f"{name}_{cls}.dat", capacity, width) for cls in range(10)]
                return [ListQueue(capacity) for _ in range(10)]

            self.queue_rgb = queues("rgb", 768, self.banksize)
            self.queue_point = queues("xyz", 1152, self.banksize)
            self.queue_rgb_global = queues("rgb_global", 768, common["global_capacity"])
            self.queue_point_global = queues("xyz_global", 1152, common["global_capacity"])

        def banks(self):
            return self.queue_rgb, self.queue_point, self.queue_rgb_global, self.queue_point_global

        def local_ifc(self, feature, bank):
            if switches["ifc"] == "chunked":
                return chunked_ifc(feature, bank, chunk_size=common["ifc_chunk"])
            return dense_ifc(feature, bank, use_checkpoint=switches["ifc"] == "checkpoint")

        def forward(self, xyz_feature, region_xyz_patch1, region_xyz_patch2, rgb_feature,
                    region_rgb_patch1, region_rgb_patch2, img_feats_rotate, imgs, idx, classlabels):
            rotated = self.rgb_head(self.rgb_mlp(img_feats_rotate).flatten(0, 1))
            xyz, rgb = self.feature_fusion(xyz_feature, rgb_feature)
            rgb = rgb[:, 1:]
            q = self.rgb_head(rgb.flatten(0, 1))
            k = self.xyz_head(xyz.flatten(0, 1))
            valid = (xyz_feature != 0).all(dim=-1)
            q_valid, k_valid = q[valid.flatten()], k[valid.flatten()]
            if len(q_valid) < 6:
                raise ValueError("R2-C rotation sampling requires at least six valid patches")
            if switches["clc"] == "chunked" and len(q_valid) > common["clc_tile"]:
                loss = chunked_clc(q_valid, k_valid, self.T, common["clc_tile"], bidirectional=True)
            else:
                loss = (self.contrastive_loss(q_valid, k_valid) + self.contrastive_loss(k_valid, q_valid)) / 2
            # Preserve R2-C rotation sampling over the unfiltered projection indices.
            rotation_idx = torch.randperm(len(q_valid))[:len(q_valid) // 6]
            loss = loss + 0.05 * self.contrastive_loss(q[rotation_idx], rotated[rotation_idx])

            self.start_iteration -= 1
            local_terms, globals_rgb, globals_xyz = [], [], []
            labels = classlabels.tolist()
            for i, cls in enumerate(labels):
                if not valid[i].any():
                    continue
                banks = [group[cls] for group in self.banks()]
                rgb_bank, xyz_bank, rgb_global_bank, xyz_global_bank = banks
                xyz_valid = xyz[i][valid[i]]
                rgb_mean = rgb[i][valid[i]].mean(dim=0)
                xyz_mean = xyz_valid.mean(dim=0)
                if (self.start_iteration <= 0 and all(len(bank) for bank in banks)
                        and len(rgb_bank) >= self.banksize - common["activation_margin"]):
                    local = self.local_ifc(rgb[i], rgb_bank).mean() + self.local_ifc(xyz_valid, xyz_bank).mean()
                    glob = dense_ifc(rgb_mean[None], rgb_global_bank).mean() + dense_ifc(xyz_mean[None], xyz_global_bank).mean()
                    local_terms.append(local + 0.4 * glob)
                    globals_rgb.append(rgb_mean)
                    globals_xyz.append(xyz_mean)
            if local_terms:
                self.ifc_active += 1
                loss = loss + 0.9 * torch.stack(local_terms).mean()
                loss = loss + 0.1 * self.contrastive_loss(
                    self.rgb_head(torch.stack(globals_rgb)), self.xyz_head(torch.stack(globals_xyz)))

            # Enqueue after every query has seen the same pre-iteration bank.
            for i, cls in enumerate(labels):
                if valid[i].any():
                    self.queue_rgb[cls].extend(rgb[i])
                    self.queue_point[cls].extend(xyz[i][valid[i]])
                    self.queue_rgb_global[cls].extend(rgb[i][valid[i]].mean(dim=0, keepdim=True))
                    self.queue_point_global[cls].extend(xyz[i][valid[i]].mean(dim=0, keepdim=True))
            return loss

    return ControlledAdapter(), r2c
