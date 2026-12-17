"""Use the verified Step 6 epoch driver with one injected loss variant."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys

from audit_step6 import ROOT, STEP6, sha, verify
from loss_model import FLAGS, attach, install_skip_empty_scaler

sys.path.insert(0,str(STEP6))
import joint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=("LOSS1","LOSS2","LOSS3","LOSS4","LOSS6"))
    p.add_argument("output",type=Path)
    a=p.parse_args()
    cfg,_,_,_,mark=verify()
    assert {k:v for k,v in cfg.items() if k!="source_sha256"}==joint.CFG
    base_adapter=joint.adapter
    def create(queue_dir):
        model,v6=base_adapter(queue_dir)
        initial=hashlib.sha256()
        for key,tensor in model.state_dict().items():
            initial.update(key.encode())
            initial.update(tensor.detach().cpu().numpy().tobytes())
        marker=a.output/"initial_weights.sha256"
        a.output.mkdir(parents=True,exist_ok=True)
        value=initial.hexdigest()
        for previous in a.output.parent.glob("LOSS*/initial_weights.sha256"):
            if previous.read_text().strip()!=value:
                raise ValueError(f"Initial adapter differs from {previous.parent.name}")
        marker.write_text(value+"\n")
        attach(model,a.variant,v6.nearest_distance)
        if a.variant=="LOSS6":
            install_skip_empty_scaler(v6)
        return model,v6
    joint.adapter=create
    joint.CFG=dict(joint.CFG, loss_variant=a.variant,loss_flags=sorted(FLAGS[a.variant]),
                   baseline_configuration_sha256=mark["configuration_sha256"],
                   loss_code_sha256={p.name:sha(p) for p in (Path(__file__),ROOT/"loss_model.py",ROOT/"configurations.json")})
    joint.pilot(a.output.resolve())
    resource_path=a.output/"resources.json"
    peak=max(json.loads(resource_path.read_text())["peak_cpu_rss_bytes"] if resource_path.exists() else 0,
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    resource_path.write_text(json.dumps(dict(peak_cpu_rss_bytes=peak))+"\n")


if __name__=="__main__":
    main()
