"""Step 5 run integrity and pixel artifact helpers."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finish(output, configuration):
    artifacts = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    payload = json.dumps(dict(configuration_sha256=digest(configuration), artifacts=artifacts), sort_keys=True)
    (output / "SUCCESS.tmp").write_text(payload + "\n")
    (output / "SUCCESS.tmp").replace(output / "SUCCESS")


def verify(output, configuration):
    marker = json.loads((output / "SUCCESS").read_text())
    stored = output / "configuration.json"
    if json.loads(stored.read_text()) != configuration or digest(stored) != marker["configuration_sha256"]:
        raise ValueError("Configuration changed")
    files = marker["artifacts"]
    required = {"configuration.json", "validation_scores.csv", "test_scores.csv", "pixel_metrics.csv", "efficiency.csv"}
    if configuration["variant"] == "INF7":
        required |= {"pixel_parameters.json", "cases.csv", "raw_index.csv"}
    else:
        required.add("image_metrics.csv")
    if not required <= files.keys() or any(digest(output / path) != checksum for path, checksum in files.items()):
        raise ValueError("Incomplete or changed completed outputs")


def save_map(output, split, sample_id, checkpoint_sha256, maps, mask, rgb_image, calibrated=None):
    relative = Path("raw") / split / Path(sample_id).with_suffix(".npz")
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(**maps, gt_mask=mask, rgb_image=rgb_image, sample_id=sample_id,
                  checkpoint_sha256=checkpoint_sha256)
    if calibrated is not None:
        arrays["calibrated"] = calibrated
    np.savez_compressed(path, **arrays)
    return relative.as_posix()
