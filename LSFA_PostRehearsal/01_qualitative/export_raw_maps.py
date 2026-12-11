"""Export V6 Bagel/Potato maps using the existing calibration inference path."""
import argparse
import csv
import json
import math
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analyze_step2 import CAL, OUT, V6, WORK, log_hash, verify_hash

MODES = ("rgb", "xyz", "fused")


def export_sample(destination, maps, rgb, mask, depth, limits, metadata):
    if mask.ndim != 2 or rgb.shape != (*mask.shape, 3):
        raise ValueError("RGB image and ground truth mask must share a pixel grid")
    for name, array in {**maps, "depth": depth}.items():
        if array.shape != mask.shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid {name} shape or values")
    np.savez_compressed(destination.with_suffix(".npz"), **maps, rgb_image=rgb, gt_mask=mask, depth=depth,
                        sample_id=metadata["sample_id"], checkpoint_sha256=metadata["checkpoint_sha256"])
    destination.with_suffix(".json").write_text(json.dumps({**metadata, "color_limits": limits}, indent=2) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    for ax, data, title, cmap in zip(axes[0], (rgb, mask, depth), ("RGB", "Ground truth", "Depth"), (None, "gray", "gray")):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
    for ax, name in zip(axes[1], MODES):
        ax.imshow(rgb)
        heatmap = ax.imshow(maps[name], cmap="magma", alpha=0.65, vmin=limits[name][0], vmax=limits[name][1])
        fig.colorbar(heatmap, ax=ax, shrink=0.7)
        ax.set_title(f"{name.upper()} overlay")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(metadata["sample_id"])
    fig.savefig(destination.with_suffix(".png"), dpi=120)
    plt.close(fig)


def smoke_test():
    import torch

    from data.mvtec3d import get_data_loader
    from data.mvtec3d_validation import get_validation_loader

    class SyntheticPredictor:
        def compute_single_s_s_map(self, pixels, *, modal):
            values = pixels + (100 if modal == "rgb" else 0)
            return values.mean(), values

        def predict(self, sample, mask, label):
            xyz_score, xyz_map = self.compute_single_s_s_map(sample[2][:, :1], modal="xyz")
            rgb_score, rgb_map = self.compute_single_s_s_map(sample[2][:, :1], modal="rgb")
            self.predictions.append((xyz_map + 0.1 * rgb_map).squeeze().numpy())
            self.diagnostic_rows.append(dict(label=int(label.item()), rgb_score=rgb_score.item(),
                                             xyz_score=xyz_score.item(), fused_score=(xyz_score + 0.1 * rgb_score).item()))

    def clear_history(method):
        method.predictions = []
        method.diagnostic_rows = []

    method = SyntheticPredictor()
    with TemporaryDirectory() as tmp:
        for category, sample_id in (("bagel", "combined/003"), ("potato", "cut/011")):
            loader = get_data_loader("test", class_name=category, img_size=224)
            index = next(i for i, pair in enumerate(loader.dataset.img_paths) if get_sample_id(pair[0]) == sample_id)
            batch = torch.utils.data.default_collate([loader.dataset[index]])
            maps, mask, depth, scores, rgb_path = collect_maps(method, batch, clear_history)
            assert "compute_single_s_s_map" not in vars(method)
            assert get_sample_id(rgb_path) == sample_id and scores["label"] == 1 and mask.any()
            np.testing.assert_array_equal(maps["xyz"], depth)
            np.testing.assert_array_equal(maps["rgb"], depth + 100)
            np.testing.assert_array_equal(maps["fused"], depth + 0.1 * (depth + 100))
            validation_loader = get_validation_loader(category)
            validation_batch = torch.utils.data.default_collate([validation_loader.dataset[0]])
            val_maps, val_mask, _, val_scores, val_path = collect_maps(method, validation_batch, clear_history)
            assert get_sample_id(val_path).startswith("good/") and val_scores["label"] == 0 and not val_mask.any()
            limits = validation_limits({name: [val_maps[name].ravel()] for name in MODES})
            path = Path(tmp) / category
            metadata = {"sample_id": sample_id, "checkpoint_sha256": "0" * 64, **scores}
            export_sample(path, maps, load_rgb(rgb_path, mask.shape), mask, depth, limits, metadata)
            with np.load(path.with_suffix(".npz")) as result:
                for name in MODES:
                    np.testing.assert_array_equal(result[name], maps[name])
                np.testing.assert_array_equal(result["gt_mask"], mask)
                np.testing.assert_array_equal(result["depth"], depth)
                assert result["sample_id"].item() == sample_id
            assert json.loads(path.with_suffix(".json").read_text())["fused_score"] == scores["fused_score"]
            with Image.open(path.with_suffix(".png")) as figure:
                figure.verify()

            expected = dict(sample_id=sample_id, **scores)
            verify_scores(sample_id, scores, expected)
            for invalid in (dict(scores, label=0), dict(scores, fused_score=scores["fused_score"] + 1)):
                try:
                    verify_scores(sample_id, invalid, expected)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Expected score verification to reject the sample")
    print("CPU tests passed for Bagel and Potato: real loaders, synthetic map capture, score checks, and NPZ/JSON/PNG.")


def get_sample_id(rgb_path):
    path = Path(rgb_path)
    return f"{path.parent.parent.name}/{path.stem}"


def read_reference(category, split):
    with (CAL / category / f"{split}_scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    reference = {row["sample_id"]: row for row in rows}
    if not reference or len(reference) != len(rows):
        raise ValueError(f"Missing or duplicate {split} sample IDs for {category}")
    return reference


def verify_scores(sample_id, scores, expected):
    if expected["sample_id"] != sample_id or int(scores["label"]) != int(expected["label"]):
        raise ValueError(f"Sample ID or label mismatch for {sample_id}")
    for key in ("fused_score", "rgb_score", "xyz_score"):
        if not math.isclose(float(scores[key]), float(expected[key]), rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f"Calibration score mismatch for {sample_id}: {key}")


def validation_limits(validation_maps):
    limits = {name: np.quantile(np.concatenate(values), [0.01, 0.99]).tolist()
              for name, values in validation_maps.items()}
    if any(not np.isfinite(bounds).all() or bounds[0] >= bounds[1] for bounds in limits.values()):
        raise ValueError("Invalid validation pixel color scale")
    return limits


def load_rgb(path, shape):
    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize((shape[1], shape[0]), Image.Resampling.BICUBIC))


def collect_maps(method, batch, clear_history):
    sample, mask, label, rgb_path = batch
    maps = {}
    original = method.compute_single_s_s_map

    def capture(*args, modal, **kwargs):
        score, array = original(*args, modal=modal, **kwargs)
        if modal in maps:
            raise ValueError(f"Duplicate {modal} map for {rgb_path[0]}")
        maps[modal] = array.detach().cpu().squeeze().numpy().copy()
        return score, array

    clear_history(method)
    method.compute_single_s_s_map = capture
    try:
        method.predict(sample, mask, label)
    finally:
        del method.compute_single_s_s_map
    if maps.keys() != {"rgb", "xyz"} or len(method.predictions) != 1 or len(method.diagnostic_rows) != 1:
        raise ValueError(f"Unexpected prediction outputs for {rgb_path[0]}")
    maps["fused"] = method.predictions[0].copy()
    return maps, mask.squeeze().numpy(), sample[2][0, 0].numpy(), method.diagnostic_rows[0], Path(rgb_path[0])


def run(category, sample_ids, destination):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run the GPU pilot in the configured WSL2 environment.")

    from evaluate_v6_calibration import CLASSES, M3DM, check_inference_mode, clear_history, get_data_loader, get_validation_loader

    checkpoint = V6 / category / "final_checkpoint.pkl"
    digest = verify_hash(checkpoint, log_hash(CAL / category / "run.log"), "V6 calibration")
    reference = read_reference(category, "test")
    validation_reference = read_reference(category, "validation")
    if not set(sample_ids) <= reference.keys():
        raise ValueError("Unknown sample IDs")
    args = argparse.Namespace(
        method_name="DINO+Point_MAE", memory_bank="multiple", rgb_backbone_name="vit_base_patch8_224_dino",
        xyz_backbone_name="Point_MAE", fusion_module_path="checkpoints/checkpoint-0.pth",
        group_size=128, num_group=1024, classname=CLASSES.index(category), epoch=19, max_sample=400,
        save_feature=False, disable_adapter=False, independent_norm=False, independent_coreset=False,
        weightpath=str(checkpoint), modality="xyz", caption=f"raw_maps_{category}",
        accfile=str(destination / "unused_acc.txt"), score_diagnostics=str(destination),
    )
    loader = get_data_loader("test", class_name=category, img_size=224)
    indices = {}
    for i, (rgb_path, _) in enumerate(loader.dataset.img_paths):
        sample_id = get_sample_id(rgb_path)
        if sample_id in sample_ids:
            indices[sample_id] = i
    if indices.keys() != set(sample_ids):
        raise ValueError("Requested sample IDs are missing from the test loader")
    runner = M3DM(args)
    with torch.no_grad():
        runner.fit(category)
        method = runner.methods[args.method_name]
        check_inference_mode(method)
        validation_maps = {mode: [] for mode in MODES}
        seen = set()
        for batch in get_validation_loader(category):
            maps, _, _, scores, rgb_path = collect_maps(method, batch, clear_history)
            sample_id = get_sample_id(rgb_path)
            if sample_id in seen or sample_id not in validation_reference or int(scores["label"]) != 0:
                raise ValueError(f"Unexpected normal validation sample: {sample_id}")
            verify_scores(sample_id, scores, validation_reference[sample_id])
            seen.add(sample_id)
            for mode in MODES:
                validation_maps[mode].append(maps[mode].ravel())
        if seen != validation_reference.keys():
            raise ValueError(f"Incomplete normal validation coverage for {category}")
        limits = validation_limits(validation_maps)
        destination.mkdir(parents=True, exist_ok=True)
        for sample_id, idx in indices.items():
            batch = torch.utils.data.default_collate([loader.dataset[idx]])
            maps, mask, depth, scores, rgb_path = collect_maps(method, batch, clear_history)
            if get_sample_id(rgb_path) != sample_id:
                raise ValueError(f"Test loader returned the wrong sample for {sample_id}")
            verify_scores(sample_id, scores, reference[sample_id])
            rgb = load_rgb(rgb_path, mask.shape)
            metadata = dict(category=category, sample_id=sample_id, checkpoint_sha256=digest, **scores,
                            color_limits_protocol="Class/method normal validation pixel P1–P99")
            export_sample(destination / sample_id.replace("/", "_"), maps, rgb, mask, depth, limits, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--category", choices=("bagel", "potato"))
    parser.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args()
    sys.path.insert(0, str(WORK / "LSFA/PatchCore"))
    if args.smoke_test:
        smoke_test()
        return
    if not args.category or not args.sample_id:
        parser.error("--category and at least one --sample-id are required")
    destination = OUT / "raw_maps" / args.category
    run(args.category, args.sample_id, destination)


if __name__ == "__main__":
    main()
