"""Check the saved Matched Exposure run without loading training tensors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def check(output):
    config_path = output / "configuration.json"
    if not config_path.exists():
        if any(output.glob("epoch-*")):
            raise ValueError("Missing configuration for existing epochs")
        print("No saved training configuration; starting a new run.", flush=True)
        return
    cfg = json.loads(config_path.read_text())
    assert cfg["training_profile"] == "full-20-matched-exposure"
    for relative, expected in cfg["source_sha256"].items():
        if sha(WORK / relative) != expected:
            raise ValueError(f"Source differs: {relative}")
    for name, key in (
        ("train_full.py", "full_entry_sha256"),
        ("train_matched_exposure.py", "matched_sampler_sha256"),
        ("matched_exposure_ids.csv", "matched_ids_sha256"),
    ):
        if sha(ROOT / name) != cfg[key]:
            raise ValueError(f"Saved experiment provenance differs: {name}")
    config_hash = sha(config_path)
    completed = sorted(p for p in output.glob("epoch-*") if (p / "SUCCESS").is_file())
    for number, epoch in enumerate(completed, 1):
        if epoch.name != f"epoch-{number:02}":
            raise ValueError("Non-contiguous completed epochs")
        marker = json.loads((epoch / "SUCCESS").read_text())
        if marker["configuration_sha256"] != config_hash:
            raise ValueError(f"Configuration differs: {epoch.name}")
        with (epoch / "loss_lr.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 161 or [int(r["iteration"]) for r in rows] != list(range((number-1)*161, number*161)):
            raise ValueError(f"Iteration coverage differs: {epoch.name}")
    if not completed:
        print("No completed epochs; starting from epoch 1.", flush=True)
        return
    latest = completed[-1]
    marker = json.loads((latest / "SUCCESS").read_text())
    if sha(latest / "adapter.pkl") != marker["adapter_sha256"]:
        raise ValueError("Latest adapter hash differs")
    # Inspect the archive directory only. The original driver loads the tensors on resume.
    with zipfile.ZipFile(latest / "resume.pt") as archive:
        if not any(name.endswith("/data.pkl") for name in archive.namelist()):
            raise ValueError("Resume archive metadata missing")
    for prefix, capacity, dim in (
        ("rgb", cfg["local_capacity"], 768),
        ("xyz", cfg["local_capacity"], 1152),
        ("rgb_global", cfg["global_capacity"], 768),
        ("xyz_global", cfg["global_capacity"], 1152),
    ):
        for cls in range(10):
            path = latest / "queues" / f"{prefix}_{cls}.dat"
            if path.stat().st_size != capacity * dim * 4:
                raise ValueError(f"Invalid queue size: {path.name}")
    if (output / "SUCCESS").exists():
        final = json.loads((output / "SUCCESS").read_text())
        if len(completed) != cfg["full_epochs"] or final != marker or sha(output / "final_checkpoint.pkl") != final["adapter_sha256"]:
            raise ValueError("Invalid final checkpoint marker")
        print("Full training already completed and verified.", flush=True)
    else:
        print(f"Verified {len(completed)}/{cfg['full_epochs']} completed epochs, latest adapter SHA256, 40 queue sizes and resume archive structure.", flush=True)
        if len(completed) == cfg["full_epochs"]:
            print("All epoch checkpoints exist; resume finalization.", flush=True)
        else:
            print(f"Resume from epoch {len(completed)+1}; {len(completed)*2576} completed image-visits.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
