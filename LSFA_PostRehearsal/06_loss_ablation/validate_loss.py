"""Validate loss gating and FIFO on CPU, then smoke-test actual CUDA V6 blocks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from audit_step6 import ROOT, STEP6
from loss_model import FLAGS, attach, install_skip_empty_scaler
sys.path.insert(0,str(STEP6))
import joint


def args(x,r,z):
    return x,None,None,r,None,None,r[:,1:],None,0,z


class Fake(nn.Module):
    def __init__(self,path):
        super().__init__()
        self.rgb_mlp=nn.Linear(3,3,bias=False)
        self.xyz_mlp=nn.Linear(3,3,bias=False)
        self.rgb_head=nn.Linear(3,3,bias=False)
        self.xyz_head=nn.Linear(3,3,bias=False)
        for prefix in ("point","rgb","point_global","rgb_global"):
            setattr(self,"queue_"+prefix,[joint.DiskQueue(path/f"{prefix}{i}.dat",4,3) for i in range(2)])
        self.start_iteration=0
        self.banksize=104  # threshold 4

    def feature_fusion(self,x,r):
        return self.xyz_mlp(x),self.rgb_mlp(r)

    def contrastive_loss(self,a,b,**kwargs):
        return (F.normalize(a)-F.normalize(b)).square().mean()


def cpu():
    assert [len(FLAGS[f"LOSS{i}"]) for i in range(7)]==[0,1,2,3,4,5,2]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        x=torch.arange(24,dtype=torch.float32).reshape(2,4,3)+1
        r=torch.arange(30,dtype=torch.float32).reshape(2,5,3)+2
        inputs=args(x,r,torch.tensor([0,1]))
        for variant in ("LOSS1","LOSS2","LOSS3","LOSS4","LOSS6"):
            torch.manual_seed(0)
            model=Fake(root/variant)
            calls=[]
            def nearest(query,bank,**kw):
                if torch.is_grad_enabled():calls.append(bank.path.name)
                return torch.cdist(query,torch.cat(list(bank.chunks()))).min(1).values
            attach(model,variant,nearest)
            empty=model(*inputs)
            assert empty.requires_grad == (variant!="LOSS6")
            assert all(len(q)==4 for g in joint.banks(model)[:2] for q in g)
            assert not calls
            result=model(*inputs)
            result.backward()
            assert torch.isfinite(result)
            expected=(4 if "local_ifc" in FLAGS[variant] else 0)+(4 if "global_ifc" in FLAGS[variant] else 0)
            assert len(calls)==expected
            assert all(model.last_loss_components[k+"_loss"].item()==0 for k in FLAGS["LOSS5"]-FLAGS[variant])
            if variant=="LOSS6":
                assert model.rgb_head.weight.grad is None and model.xyz_head.weight.grad is None
    return dict(status="PASS",queue_insertion_all_flags=True,disabled_ifc_no_gradient_calls=True,
                disabled_clc_heads_no_gradient=True,ifc_only_empty_bank_no_graph=True)


def gpu():
    joint.configure_gpu()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        base=Path(tmp)
        x=torch.randn(2,1152,1152,device="cuda")*.03
        r=torch.randn(2,1153,768,device="cuda")*.03
        z=torch.tensor([0,7])
        values={}
        for variant in ("LOSS1","LOSS2","LOSS3","LOSS4","LOSS5","LOSS6"):
            joint.configure_gpu()
            model,v6=joint.adapter(base/variant)
            attach(model,variant,v6.nearest_distance)
            if variant=="LOSS5":assert model.forward.__func__ is v6.FeatureFusionBlock.forward
            # Use real queue implementation and active warm-up behavior with a small occupancy threshold.
            model.banksize=108
            torch.manual_seed(0)
            for group in joint.banks(model):
                if variant!="LOSS6":
                    for cls in (0,7):
                        q=group[cls]
                        q.extend(torch.randn(8,q.dim)*.11)
            opt=joint.optimizer_for(model)
            scaler=torch.cuda.amp.GradScaler(init_scale=128)
            if variant=="LOSS6":
                install_skip_empty_scaler(v6)
                window=v6.NativeScaler()
                window.load_state_dict(scaler.state_dict())
                updates=[]
                opt.register_step_post_hook(lambda *a:updates.append(1))
                # Entire empty window: no gradients, weight decay or scaler step.
                for boundary in (False,True):
                    window(torch.zeros((),device="cuda"),opt,parameters=model.parameters(),update_grad=boundary)
                assert not updates
                with torch.no_grad(),torch.cuda.amp.autocast():model(*args(x,r,z))
            with torch.cuda.amp.autocast():loss=model(*args(x,r,z))
            if variant=="LOSS6":
                window(loss,opt,parameters=model.parameters(),update_grad=False)
                window(torch.zeros((),device="cuda"),opt,parameters=model.parameters(),update_grad=True)
                assert len(updates)==1 and model.rgb_head.weight.grad is None
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
            assert bool(torch.isfinite(loss))
            values[variant]=dict(loss=float(loss.detach()),gradient_tensors=len(grads),
                                 ifc_active_samples=model.last_loss_components["memory_active_samples"],
                                 original_forward=variant=="LOSS5")
            if variant=="LOSS6":v6.NativeScaler=v6.NativeScaler.__bases__[0]
            del model,opt,loss
            torch.cuda.empty_cache()
    return dict(status="PASS",variants=values,amp_empty_and_mixed_windows_verified=True,
                scope="one synthetic mixed-class backward per variant with active-eligible queues")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("cpu","gpu"))
    a=parser.parse_args()
    value=cpu() if a.mode=="cpu" else gpu()
    (ROOT/f"{a.mode}_validation.json").write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps(value))
