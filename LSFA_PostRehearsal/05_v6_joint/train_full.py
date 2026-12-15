"""Run the V6-Joint epoch driver with the full 20-epoch schedule."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def full_config(base):
    epochs = base["full_epochs"]
    if epochs != 20:
        raise ValueError("Step 6 Full Training requires full_epochs=20")
    # The existing driver uses pilot_epochs as its execution and LR horizon.
    return dict(base, pilot_epochs=epochs, training_profile="full-20",
                full_entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def check_output(output, config):
    if not output.exists():
        return
    config_path = output / "configuration.json"
    if config_path.exists():
        stored = json.loads(config_path.read_text())
        if any(stored.get(key) != value for key, value in config.items()):
            raise ValueError("Output contains a different training run; use a new directory")
    elif any(p.name not in {".lock", "training.log"} for p in output.iterdir()):
        raise ValueError("Output directory already contains files from another run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "full_training")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    config = full_config(json.loads((ROOT / "configuration.json").read_text()))
    check_output(output, config)
    if args.check_only:
        print("V6-Joint Full Training: 20 actual epochs and a 20-epoch LR horizon.")
        return
    import joint

    joint.CFG = config
    joint.pilot(output)


if __name__ == "__main__":
    main()
