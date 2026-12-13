"""Check that an existing training run matches the current experiment and checkpoint."""
import hashlib
import json
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(variant, output):
    here = Path(__file__).resolve().parent
    workspace = here.parents[1]
    current = json.loads((here / "configurations.json").read_text())
    config_path = output / "configuration.json"
    saved = json.loads(config_path.read_text())
    if (saved["variant"] != variant or saved["common"] != current["common"]
            or saved["switches"] != current["variants"][variant]):
        raise ValueError("Configuration differs")
    if (output / "SUCCESS").read_text().strip() != sha256(config_path):
        raise ValueError("Configuration checksum differs")
    for relative, expected in saved["source_sha256"].items():
        if sha256(workspace / relative) != expected:
            raise ValueError(f"Source differs: {relative}")
    checksum, name = (output / "checkpoint.sha256").read_text().split()
    if name != "final_checkpoint.pkl" or sha256(output / name) != checksum:
        raise ValueError("Final checkpoint checksum differs")


if __name__ == "__main__":
    try:
        verify(sys.argv[1], Path(sys.argv[2]))
    except (OSError, ValueError, KeyError) as error:
        print(f"{sys.argv[1]}: {error}", file=sys.stderr)
        sys.exit(1)
