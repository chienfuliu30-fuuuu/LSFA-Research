"""Loss subsets on V6 features and V6 class-specific DiskQueues."""
from functools import partial
import json
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FLAGS = {k: frozenset(v) for k,v in json.loads((ROOT/"configurations.json").read_text()).items()}


def attach(model, variant, nearest):
    flags = FLAGS[variant]
    if variant == "LOSS5":
        return model  # Exact original V6 code path.
    if not flags:
        raise ValueError("LOSS0 has no training pass")
    model.forward = MethodType(partial(ablate, flags=flags, nearest=nearest), model)
    model.loss_diag_recorded = False
    return model


def ablate(model, xyz_feature, region_xyz_patch1, region_xyz_patch2, rgb_feature,
           region_rgb_patch1, region_rgb_patch2, img_feats_rotate, imgs, idx, classlabels, *, flags, nearest):
    xyz, rgb_all = model.feature_fusion(xyz_feature, rgb_feature)
    rgb = rgb_all[:, 1:]
    valid = (xyz_feature != 0).all(dim=-1)
    flat = valid.flatten().nonzero().flatten()
    if not len(flat):
        raise RuntimeError("No valid XYZ patches")
    # Same CUDA RNG draw as V6. Skipping its loss avoids building a gradient graph.
    rotation_n = len(flat)//6
    rotation_indices = flat[torch.randperm(len(flat),device=flat.device)[:rotation_n]] if rotation_n else flat[:0]
    zero = xyz.new_zeros(())
    terms = {key:zero for key in ("local_clc","global_clc","local_ifc","global_ifc","rotation")}
    if "local_clc" in flags or ("rotation" in flags and rotation_n):
        q = model.rgb_head(rgb.flatten(0,1))
    if "local_clc" in flags:
        k = model.xyz_head(xyz.flatten(0,1))
        terms["local_clc"] = model.contrastive_loss(q[flat],k[flat],bidirectional=True)
    if "rotation" in flags and rotation_n:
        rotated = model.rgb_head(model.rgb_mlp(img_feats_rotate).flatten(0,1))
        terms["rotation"] = .05*model.contrastive_loss(q[rotation_indices],rotated[rotation_indices])

    model.start_iteration -= 1
    local, glob, means_rgb, means_xyz, queue_data = [], [], [], [], []
    eligible = []
    for i,cls in enumerate(classlabels.tolist()):
        rows = valid[i]
        fx,fr = xyz[i][rows],rgb[i]
        if not len(fx):
            continue
        mx,mr = fx.mean(0),fr[rows].mean(0)
        bx,br,gx,gr = (model.queue_point[cls], model.queue_rgb[cls],
                       model.queue_point_global[cls], model.queue_rgb_global[cls])
        queue_data.append((bx,br,gx,gr,fx,fr,mx,mr))
        if model.start_iteration <= 0 and len(br) >= model.banksize-100 and all(map(len,(bx,br,gx,gr))):
            eligible.append((bx,br,fx,fr))
            if "local_ifc" in flags:
                local.append(nearest(fx,bx,chunk_size=4096).mean()+nearest(fr,br,chunk_size=4096).mean())
            if "global_ifc" in flags:
                glob.append(nearest(mr[None],gr).mean()+nearest(mx[None],gx).mean())
            if "global_clc" in flags:
                means_rgb.append(mr); means_xyz.append(mx)
    count = len(eligible)
    if local:
        terms["local_ifc"] = .9*torch.stack(local).mean()
    if glob:
        terms["global_ifc"] = .9*.4*torch.stack(glob).mean()
    if means_rgb:
        terms["global_clc"] = .1*model.contrastive_loss(
            model.rgb_head(torch.stack(means_rgb)),model.xyz_head(torch.stack(means_xyz)))
    diagnostics={}
    if eligible and (not model.loss_diag_recorded or -model.start_iteration % 166 == 0):
        # Sparse diagnostics only. No extra gradients or mutation of the banks.
        with torch.no_grad():
            indices=flat[:128]
            qd=F.normalize(model.rgb_head(rgb.flatten(0,1)[indices]).float(),dim=1)
            kd=F.normalize(model.xyz_head(xyz.flatten(0,1)[indices]).float(),dim=1)
            positive=(qd*kd).sum(1).mean()
            negative=(qd*kd.roll(1,0)).sum(1).mean() if len(qd)>1 else float("nan")
            bx,br,fx,fr=eligible[0]
            diagnostics=dict(positive_cosine=positive,negative_cosine=negative,cosine_gap=positive-negative,
              nearest_neighbor_mean=(nearest(fx[:128],bx).mean()+nearest(fr[:128],br).mean())/2,
              xyz_feature_variance=xyz.flatten(0,1)[indices].float().var(dim=0,unbiased=False).mean(),
              rgb_feature_variance=rgb.flatten(0,1)[indices].float().var(dim=0,unbiased=False).mean())
            model.loss_diag_recorded=True
    # Each modality is independent, so ordered insertion within a class preserves V6 FIFO.
    for bx,br,gx,gr,fx,fr,mx,mr in queue_data:
        bx.extend(fx.detach());br.extend(fr.detach())
        gx.extend(mx.detach());gr.extend(mr.detach())
    active = count if {"local_ifc","global_ifc"} & flags else 0
    model.last_loss_components = dict(**{k+"_loss":v.detach() for k,v in terms.items()},
         memory_active_samples=active,ifc_eligible_samples=count,**diagnostics)
    # Preserve V6's per-sample local/global IFC combination and addition order.
    if local and glob:
        ifc = .9*torch.stack([a + .4*b for a,b in zip(local,glob)]).mean()
    else:
        ifc = terms["local_ifc"]+terms["global_ifc"]
    return ((terms["local_clc"]+terms["rotation"])+ifc)+terms["global_clc"]


def install_skip_empty_scaler(v6):
    original = v6.NativeScaler

    class SkipEmpty(original):
        def __init__(self):
            super().__init__()
            self.active = False

        def __call__(self, loss, optimizer, *, update_grad=True, **kwargs):
            self.active |= loss.requires_grad
            if not self.active:
                return None
            if not loss.requires_grad:
                if not update_grad:
                    return None
                # Finish an earlier active microbatch's gradients without connecting any new parameter.
                loss = loss.detach().requires_grad_()
            result = super().__call__(loss, optimizer, update_grad=update_grad, **kwargs)
            if update_grad:
                self.active = False
            return result

    v6.NativeScaler = SkipEmpty
