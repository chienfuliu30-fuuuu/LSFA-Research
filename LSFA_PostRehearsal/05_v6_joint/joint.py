"""Reuse V6 adapter, queues, and epoch engine for joint training and bounded tests."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
V6 = WORK / "LSFA/Adaptation"
sys.path.insert(0, str(V6))
from disk_queue import DiskQueue
from data import mvtec3d
from utils.lr_sched_v5 import adjust_learning_rate_update

CFG = json.loads((ROOT / "configuration.json").read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(data)
    return checksum.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def csv_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def training_data():
    mvtec3d.DATASETS_PATH = str(WORK / "datasets/mvtec3d_preprocessed")
    ds = mvtec3d.MVTec3DTrainFeaturesALL("bagel", 224)
    labels = list(map(int, ds.classlabels))
    classes = mvtec3d.mvtec3d_classes()
    assert len(ds) == 2656 and set(labels) == set(range(10))
    assert all(Path(rgb).stem == Path(xyz).stem and Path(rgb).parents[3].name == classes[label]
               and Path(xyz).parents[3].name == classes[label]
               for (rgb, xyz), label in zip(ds.img_paths, labels))
    return ds, labels


def configure_gpu():
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    random.seed(CFG["seed"])
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cudnn.benchmark = True


def adapter(queue_dir):
    import fusion_pretrain_v6 as v6
    os.environ["LSFA_QUEUE_DIR"] = str(queue_dir)
    model = v6.FeatureFusionBlock().cuda().train()
    model.start_iteration = CFG["ifc_warmup"]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==24006400
    assert all(isinstance(b[0],v6.Block) for b in (model.rgb_mlp,model.xyz_mlp))
    groups = banks(model)
    assert [len(g) for g in groups] == [10]*4
    assert len({q.path for g in groups for q in g})==40
    assert [g[0].capacity for g in groups]==[60000,60000,100,100]
    return model, v6


def banks(model):
    return [model.queue_point, model.queue_rgb, model.queue_point_global, model.queue_rgb_global]


def snapshot(queues, output):
    output.mkdir()
    index = []
    for q in queues:
        q.flush()
        subprocess.run(["cp", "--reflink=auto", "--sparse=always", str(q.path), str(output/q.path.name)], check=True)
        index.append(dict(name=q.path.name,size=q.size,write_pos=q.write_pos,
                          capacity=q.capacity,dim=q.dim))
    return index


def restore_queues(queues, directory, index):
    assert len(queues)==len(index)
    for q, meta in zip(queues,index):
        assert (q.path.name,q.capacity,q.dim)==(meta["name"],meta["capacity"],meta["dim"])
        assert 0<=meta["size"]<=q.capacity and 0<=meta["write_pos"]<q.capacity
        path=directory/q.path.name
        if path.stat().st_size != q.capacity*q.dim*4:
            raise ValueError(f"Invalid queue file size: {q.path.name}")
        saved=np.memmap(path,mode="r",dtype=np.float32,shape=(q.capacity,q.dim))
        q.data[:]=saved
        q.size,q.write_pos=meta["size"],meta["write_pos"]


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(),lr=CFG["lr"],betas=(.9,.95),weight_decay=.01)


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state(),
                random=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["random"])


def cpu(output):
    _,labels=training_data()
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        q=DiskQueue(base/"one.dat",5,1)
        other=DiskQueue(base/"two.dat",5,1)
        q.extend(torch.arange(7).view(-1,1))
        q.extend(torch.tensor([[8.],[9.]]))
        assert len(other)==0
        expected=torch.tensor([[4.],[5.],[6.],[8.],[9.]])
        torch.testing.assert_close(torch.cat(list(q.chunks(3))),expected,rtol=0,atol=0)
        index=snapshot([q,other],base/"snapshot")
        resumed=base/"resumed"
        resumed.mkdir()
        restored=[DiskQueue(resumed/name,5,1) for name in ("one.dat","two.dat")]
        restore_queues(restored,base/"snapshot",index)
        assert len(restored[1])==0 and restored[0].write_pos==q.write_pos
        torch.testing.assert_close(torch.cat(list(restored[0].chunks(2))),expected,rtol=0,atol=0)
    p=torch.nn.Parameter(torch.tensor([2.]))
    opt=torch.optim.SGD([p],lr=0)
    args=SimpleNamespace(**CFG,epochs=2)
    rates=[adjust_learning_rate_update(opt,e,step,166,args) for e in range(2) for step in (0,164)]
    assert math.isclose(rates[0],.0003/83) and math.isclose(rates[1],.0003) and rates[-1]>.000001
    write_json(output,dict(status="PASS",dataset_count=len(labels),class_counts=Counter(labels),
        class_rgb_xyz_metadata_alignment=True,disk_fifo_and_restore=True,lr_boundary_rates=rates,
        pilot_expected_iterations=332,pilot_expected_updates=166))


def io():
    pairs=(line.split() for line in Path("/proc/self/io").read_text().splitlines())
    return {k.rstrip(":"):int(v) for k,v in pairs}


def stress(bs, output):
    configure_gpu()
    temporary = tempfile.TemporaryDirectory(prefix=f"banks-bs{bs}-", dir=output.parent)
    checkpoint_dir = Path(temporary.name)
    result=dict(batch_size=bs,tokens_per_sample=3136,status="ERROR",ifc_warmup=0)
    before=io()
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        import fusion_pretrain_v6 as v6
        model,_=adapter(checkpoint_dir)
        groups=banks(model)
        # Two populated classes, each full; unused classes remain initialized and empty.
        fill_rng=torch.Generator().manual_seed(381)
        for group in groups:
            for cls in (0,7):
                q=group[cls]
                for i in range(0,q.capacity,4096):
                    q.extend(torch.randn(min(4096,q.capacity-i),q.dim,generator=fill_rng)*.11)
                assert len(q)==q.capacity
        labels=torch.tensor([0,7]*(bs//2))
        assert all(len(g[c])==0 for g in groups for c in range(10) if c not in (0,7))
        ids={id(bank):(c,modality) for modality,g in enumerate(groups) for c,bank in enumerate(g)}
        observed=[]
        ifc_grads=[]
        clc_grads=[]
        original=v6.nearest_distance
        clc_original=v6.chunked_contrastive_loss
        def trace(query, queue, *args, **kwargs):
            observed.append(ids[id(queue)])
            value=original(query,queue,*args,**kwargs)
            value.register_hook(lambda grad: ifc_grads.append(grad.detach()))
            return value
        def clc_trace(*args, **kwargs):
            value=clc_original(*args,**kwargs)
            value.register_hook(lambda grad: clc_grads.append(grad.detach()))
            return value
        v6.nearest_distance=trace
        v6.chunked_contrastive_loss=clc_trace
        shape=(bs,3136)
        xyz=torch.randn(*shape,1152,device="cuda")*.03
        xyz[:,::4]=0
        rgb=torch.randn(bs,3137,768,device="cuda")*.03
        rotated=torch.randn(*shape,768,device="cuda")*.03
        counts=torch.bincount(labels,weights=(xyz!=0).all(dim=-1).sum(dim=1).cpu().float(),minlength=10)
        scaler=torch.cuda.amp.GradScaler(init_scale=128)
        opt=optimizer_for(model)
        start_kernel=time.perf_counter()
        with torch.cuda.amp.autocast():
            loss=model(xyz,None,None,rgb,None,None,rotated,None,0,labels)
        torch.cuda.synchronize()
        mid=time.perf_counter()
        scaler.scale(loss).backward()
        torch.cuda.synchronize()
        end_backward=time.perf_counter()
        scaler.unscale_(opt)
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        terms={k:float(v) for k,v in model.last_loss_components.items()}
        assert math.isfinite(loss.item()) and terms["memory_loss"]>0 and terms["local_loss"]>0
        assert observed==[(int(c),m) for c in labels for m in (0,1,3,2)], "IFC lookup crossed class or modality order"
        assert len(ifc_grads)==4*bs and clc_grads
        assert all(bool(torch.isfinite(g).all() and g.abs().sum()>0) for g in ifc_grads+clc_grads)
        assert terms["memory_active_samples"]==bs
        update=[]
        opt.register_step_post_hook(lambda *a: update.append(1))
        scaler.step(opt)
        scaler.update()
        assert len(update)==1
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start_kernel
        for group in groups:
            for cls in (0,7):group[cls].flush()
        n=int(counts.sum())
        result.update(status="PASS",initialization_seconds=start_kernel-start,forward_seconds=mid-start_kernel,
                      backward_seconds=end_backward-mid,seconds_per_iteration=seconds,samples_per_second=bs/seconds,
                      actual_valid_feature_count=n,ifc_active_ratio=terms["memory_active_samples"]/bs,
                      class_isolation=True,clc_backward=True,ifc_backward=True,local_loss=terms["local_loss"],ifc_inclusive_loss=terms["memory_loss"],
                      cross_class_negative_fraction=(n*n-float(counts.square().sum()))/(n*(n-1)),
                      adapter_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad))
    except Exception as exc:
        result["status"]="OOM" if isinstance(exc,torch.cuda.OutOfMemoryError) else "ERROR"
        (output.parent/f"{output.stem}_error.log").write_text(traceback.format_exc())
        result["error"]=(str(exc).splitlines() or [type(exc).__name__])[0]
    after=io()
    result.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                  peak_cpu_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  read_bytes=after["read_bytes"]-before["read_bytes"],
                  write_bytes=after["write_bytes"]-before["write_bytes"])
    write_json(output,result)
    print(json.dumps(result),flush=True)
    if result["status"]!="PASS":sys.exit(1)


class Curve:
    def __init__(self, directory):
        self.log_dir=directory.name
        self.rows={}
    def add_scalar(self,key,value,index):
        if key.startswith("train/"):
            self.rows.setdefault(index,dict(iteration=index))[key.removeprefix("train/")]=float(value)
    def flush(self):
        pass


def pilot(output):
    configure_gpu()
    dataset,labels=training_data()
    sampler=torch.utils.data.DistributedSampler(dataset,num_replicas=1,rank=0,seed=CFG["seed"],shuffle=True)
    loader=torch.utils.data.DataLoader(dataset,sampler=sampler,batch_size=16,drop_last=True)
    source_files=[ROOT/"joint.py",ROOT/"configuration.json"]+[V6/p for p in (
        "fusion_pretrain_v6.py","engine_fusion_pretrain_v5.py","chunked_clc.py","disk_queue.py",
        "ifc_distance_v5.py","data/mvtec3d.py","models/models_v5.py","utils/lr_sched_v5.py","utils/misc.py")]
    config=dict(CFG,source_sha256={p.relative_to(WORK).as_posix():digest(p) for p in source_files})
    output.mkdir(parents=True,exist_ok=True)
    config_path=output/"configuration.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError("Pilot configuration changed; choose a new directory")
    write_json(config_path,config)
    cfg_hash=digest(config_path)
    if (output/"SUCCESS").exists():
        marker=json.loads((output/"SUCCESS").read_text())
        if marker != dict(configuration_sha256=cfg_hash,adapter_sha256=digest(output/"final_checkpoint.pkl")):
            raise ValueError("Invalid completed pilot")
        print("Verified completed pilot; skipping.")
        return
    scratch=Path(tempfile.mkdtemp(prefix="attempt-",dir=output))
    model,v6=adapter(scratch/"live_banks")
    queues=[q for group in banks(model) for q in group]
    v6.data.mvtec3d.DATASETS_PATH=mvtec3d.DATASETS_PATH
    backbone=v6.Model().cuda().eval()
    opt=optimizer_for(model)
    scaler=v6.NativeScaler()
    args=SimpleNamespace(**CFG,epochs=CFG["pilot_epochs"])
    completed=sorted(p for p in output.glob("epoch-*") if (p/"SUCCESS").is_file())
    start=0
    history=[]
    if completed:
        latest=completed[-1]
        adapter_hash=digest(latest/"adapter.pkl")
        if json.loads((latest/"SUCCESS").read_text())!=dict(configuration_sha256=cfg_hash,adapter_sha256=adapter_hash):
            raise ValueError("Invalid saved epoch")
        saved=torch.load(latest/"resume.pt",map_location="cpu")
        start=saved["next_epoch"]
        model.load_state_dict(torch.load(latest/"adapter.pkl",map_location="cpu"))
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        model.start_iteration=saved["ifc_iteration"]
        restore_queues(queues, latest/"queues", saved["queue_index"])
        restore_rng(saved["rng"])
        history=saved["history"]
    updates=[]
    opt.register_step_post_hook(lambda *a: updates.append(1))
    for epoch in range(start,CFG["pilot_epochs"]):
        sampler.set_epoch(epoch)
        exposure=Counter(labels[i] for i in sampler)
        dest=scratch/f"epoch-{epoch+1:02}"
        dest.mkdir()
        curve=Curve(dest)
        step_start=len(updates)
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        encountered=[]
        def log_composition(module, inputs):
            ids=inputs[-1].tolist()
            counts=(inputs[0]!=0).all(dim=-1).sum(dim=1).tolist()
            local=np.bincount(ids,weights=counts,minlength=10)
            eligible=[cls for cls,count in zip(ids,counts)
                      if count and len(module.queue_rgb[cls])>=module.banksize-100
                      and all(len(group[cls]) for group in banks(module))]
            global_counts=np.bincount(eligible,minlength=10)
            encountered.append((local,global_counts))
        instrumentation=model.register_forward_pre_hook(log_composition)
        try:
            stats=v6.train_one_epoch(model,loader,opt,torch.device("cuda"),epoch,scaler,
                                    log_writer=curve,model_backbone=backbone,args=args)
        finally:
            instrumentation.remove()
        for row,(local,global_counts) in zip(curve.rows.values(),encountered):
            for name, counts in (("local",local),("global",global_counts)):
                n=int(counts.sum())
                row[f"{name}_cross_class_negative_fraction"]=(n*n-float(counts@counts))/(n*(n-1)) if n>1 else ""
            row["valid_features"]=int(local.sum())
            row["local_valid_counts_by_class"]=json.dumps(local.astype(int).tolist())
        torch.cuda.synchronize()
        history.append(dict(epoch=epoch+1,iterations=len(loader),optimizer_updates=len(updates)-step_start,
                           exposure=sum(exposure.values()),per_class_exposure=dict(exposure),
                           wall_seconds=time.perf_counter()-tick,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),**stats))
        csv_rows(dest/"loss_lr.csv",list(curve.rows.values()))
        torch.save(model.state_dict(),dest/"adapter.pkl")
        idx=snapshot(queues,dest/"queues")
        torch.save(dict(next_epoch=epoch+1,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                        ifc_iteration=model.start_iteration,queue_index=idx,rng=rng_state(),history=history),
                   dest/"resume.pt")
        write_json(dest/"SUCCESS",dict(configuration_sha256=cfg_hash,adapter_sha256=digest(dest/"adapter.pkl")))
        dest.rename(output/dest.name)
    latest=output/f"epoch-{CFG['pilot_epochs']:02}"
    temp=output/"final_checkpoint.tmp"
    if temp.exists():
        temp.unlink()
    temp.hardlink_to(latest/"adapter.pkl")
    temp.replace(output/"final_checkpoint.pkl")
    checksum=digest(output/"final_checkpoint.pkl")
    write_json(output/"training_summary.json",dict(epochs=history,checkpoint_sha256=checksum,
               adapter_count=1,adapter_parameters=24006400,storage_bytes=(output/"final_checkpoint.pkl").stat().st_size))
    write_json(output/"SUCCESS",dict(configuration_sha256=cfg_hash,adapter_sha256=checksum))


def functional(output):
    configure_gpu()
    with tempfile.TemporaryDirectory(prefix="joint-functional-",dir=output.parent) as tmp:
        model,v6=adapter(Path(tmp)/"banks")
        opt=optimizer_for(model)
        scaler=v6.NativeScaler()
        scaler.load_state_dict(torch.cuda.amp.GradScaler(init_scale=128).state_dict())
        updates=[]
        opt.register_step_post_hook(lambda *a: updates.append(opt.param_groups[0]["lr"]))
        x=torch.randn(2,8,1152)*.03
        r=torch.randn(2,9,768)*.03
        images=torch.randn(2,3,4,4)
        z=torch.tensor([0,7])
        packed=(images,z,x,r,(x,x,x,x,images))
        loader=[(packed,None)]*3
        class Backbone(torch.nn.Module):
            def forward(self, images):
                return torch.zeros(images.shape[0],768,2,4,device=images.device)
        curve=Curve(Path(tmp))
        v6.train_one_epoch(model,loader,opt,torch.device("cuda"),0,scaler,
                           log_writer=curve,model_backbone=Backbone(),args=SimpleNamespace(**CFG,epochs=2))
        assert len(updates)==2 and all(math.isfinite(v["total_loss"]) for v in curve.rows.values())
        first=model.rgb_head.weight.detach().clone()
        path=Path(tmp)/"checkpoint.pt"
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict()),path)
        with torch.no_grad():
            model.rgb_head.weight.zero_()
        saved=torch.load(path,map_location="cpu")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.testing.assert_close(model.rgb_head.weight,first,rtol=0,atol=0)
        assert opt.state[model.rgb_head.weight]["step"].item()==2
        assert len(curve.rows)==3
        write_json(output,dict(status="PASS",microbatches=3,optimizer_updates=2,
                               accumulation_windows=[2,1],update_learning_rates=updates,
                               checkpoint_save_load=True,optimizer_scaler_resume=True,scope="synthetic small tensors; actual V6 epoch engine"))



def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("cpu","stress","functional","pilot"))
    p.add_argument("--batch-size",type=int,choices=(8,16))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=a.output.resolve()
    if a.mode=="cpu":
        cpu(out)
    elif a.mode=="stress":
        if a.batch_size is None:p.error("--batch-size required")
        stress(a.batch_size,out)
    elif a.mode=="functional":
        functional(out)
    else:
        pilot(out)


if __name__=="__main__":
    main()
