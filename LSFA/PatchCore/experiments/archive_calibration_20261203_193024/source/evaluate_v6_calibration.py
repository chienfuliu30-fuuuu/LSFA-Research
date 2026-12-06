import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from data.mvtec3d import (
    mvtec3d_classes,
    get_data_loader
)

from data.mvtec3d_validation import (
    get_validation_loader
)

from m3dm_runner import M3DM

from score_calibration import ModalityScoreFusion


CLASSES = mvtec3d_classes()

EXPECTED_VAL = [
    22, 23, 29, 22, 34,
    27, 42, 33, 33, 29
]

ROOT = Path(
    "experiments/v6_calibration"
)

TRAIN = Path(
    "../Adaptation/experiments/v6_convergence"
)

OLD = Path(
    "experiments/v6_score_diagnostics"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def clear_history(method):

    names = [
        "image_preds",
        "image_labels",
        "pixel_preds",
        "pixel_labels",
        "predictions",
        "gts",
        "image_preds_ori",
        "pixel_preds_ori",
        "predictions_ori",
        "diagnostic_rows"
    ]

    for name in names:

        value = getattr(method, name)

        if not isinstance(value, list):
            raise TypeError(name)

        value.clear()

    method.diagnostic_modal.clear()


def check_inference_mode(method):

    active = []

    for name, module in method.named_modules():

        if not module.training:
            continue

        if isinstance(
            module,
            torch.nn.modules.batchnorm._BatchNorm
        ):
            active.append(name)

        elif isinstance(
            module,
            torch.nn.modules.dropout._DropoutNd
        ) and module.p > 0:
            active.append(name)

        elif getattr(module, "drop_prob", 0):
            active.append(name)

    if active:
        raise RuntimeError(
            "Active stochastic/BN modules: "
            + str(active)
        )


@torch.no_grad()
def extract_scores(method, loader, split):

    rows = []

    clear_history(method)

    for idx, batch in enumerate(
        tqdm(loader, desc=f"{split} scores")
    ):

        sample, mask, label, rgb_path = batch

        method.predict(sample, mask, label)

        if len(method.diagnostic_rows) != 1:
            raise RuntimeError(
                "Unexpected diagnostic row count"
            )

        row = dict(method.diagnostic_rows[0])

        row["sample_index"] = idx

        row["sample_id"] = (
            Path(rgb_path[0]).parent.parent.name
            + "/" +
            Path(rgb_path[0]).stem
        )

        if split == "validation":
            assert row["label"] == 0

        rows.append(row)

        # Prevent validation/test histories
        # from accumulating pixel maps.
        clear_history(method)

    df = pd.DataFrame(rows)

    assert len(df) == len(loader.dataset)
    assert not df["sample_id"].duplicated().any()

    assert np.isfinite(
        df[
            ["xyz_score", "rgb_score", "fused_score"]
        ].to_numpy()
    ).all()

    return df


def run(class_idx):

    cls = CLASSES[class_idx]

    out = ROOT / cls
    out.mkdir(parents=True, exist_ok=True)

    success = out / "SUCCESS"

    if success.exists():
        success.unlink()

    weight = (
        TRAIN / cls / "final_checkpoint.pkl"
    ).resolve()

    assert (TRAIN / cls / "SUCCESS").exists()
    assert weight.is_file()

    weight_hash = sha256(weight)

    print("\n===== EXPERIMENT SETTINGS =====")
    print("Category:", cls)
    print("Checkpoint SHA256:", weight_hash)
    print("Adapter: V6 Epoch 19")
    print("Independent Norm: False")
    print("Independent Coreset: False")

    args = argparse.Namespace(
        method_name="DINO+Point_MAE",
        memory_bank="multiple",
        rgb_backbone_name="vit_base_patch8_224_dino",
        xyz_backbone_name="Point_MAE",
        fusion_module_path="checkpoints/checkpoint-0.pth",
        group_size=128,
        num_group=1024,
        classname=class_idx,
        epoch=19,
        max_sample=400,
        save_feature=False,
        disable_adapter=False,
        independent_norm=False,
        independent_coreset=False,
        weightpath=str(weight),
        modality="xyz",
        caption=f"v6_calibration_{cls}",
        accfile=str(out / "acc.txt"),
        score_diagnostics=str(out)
    )

    # Build exactly one memory bank.
    runner = M3DM(args)
    runner.fit(cls)

    method = runner.methods["DINO+Point_MAE"]

    check_inference_mode(method)

    print("\n===== MEMORY BANK =====")
    print("XYZ:", tuple(method.patch_xyz_lib.shape))
    print("RGB:", tuple(method.patch_rgb_lib.shape))

    # Stage 1: normal validation scores.
    val_loader = get_validation_loader(cls)

    assert len(val_loader.dataset) == (
        EXPECTED_VAL[class_idx]
    )

    val = extract_scores(
        method, val_loader, "validation"
    )

    assert set(val["label"]) == {0}

    val.to_csv(
        out / "validation_scores.csv",
        index=False
    )

    # Stage 2: fit calibration WITHOUT test data.
    calibrators = {}
    parameters = {}

    for name, mode in [
        ("F2", "zscore"),
        ("F3", "robust")
    ]:

        fusion = ModalityScoreFusion(
            method=mode,
            alpha=0.5
        )

        fusion.fit(
            val["xyz_score"].to_numpy(),
            val["rgb_score"].to_numpy()
        )

        calibrators[name] = fusion

        parameters[name] = fusion.parameters()

        print(f"\n===== {name} PARAMETERS =====")

        print(
            json.dumps(
                parameters[name],
                indent=2
            )
        )

    # Save parameters before reading test data.
    with open(
        out / "calibration_parameters.json", "w"
    ) as f:

        json.dump(parameters, f, indent=2)

    # Stage 3: test scores from SAME memory bank.
    test_loader = get_data_loader(
        "test",
        class_name=cls,
        img_size=224
    )

    test = extract_scores(
        method, test_loader, "test"
    )

    assert set(test["label"]) == {0, 1}

    xyz = test["xyz_score"].to_numpy()
    rgb = test["rgb_score"].to_numpy()

    for name, fusion in calibrators.items():

        test[f"{name}_score"] = (
            fusion.transform(xyz, rgb)
        )

    test.to_csv(
        out / "test_scores.csv",
        index=False
    )

    # Stage 4: GT used only for evaluation.
    y = test["label"].to_numpy()

    scores = {
        "F0": "fused_score",
        "XYZ": "xyz_score",
        "RGB": "rgb_score",
        "F2": "F2_score",
        "F3": "F3_score"
    }

    result = {
        "Category": cls,
        "Validation_Count": len(val),
        "Test_Count": len(test)
    }

    for name, column in scores.items():

        result[name] = float(
            roc_auc_score(y, test[column]) * 100
        )

    result["F2_Lambda"] = (
        parameters["F2"]["effective_lambda"]
    )

    result["F3_Lambda"] = (
        parameters["F3"]["effective_lambda"]
    )

    result["F2_Delta_pp"] = (
        result["F2"] - result["F0"]
    )

    result["F3_Delta_pp"] = (
        result["F3"] - result["F0"]
    )

    # Compare freshly generated F0 with old F0.
    old_file = (
        OLD / cls / "epoch19/image_scores.csv"
    )

    if old_file.exists():

        old = pd.read_csv(old_file)

        result["Previous_F0"] = float(
            roc_auc_score(
                old["label"], old["fused_score"]
            ) * 100
        )

        result["F0_Reproduction_Delta_pp"] = (
            result["F0"] - result["Previous_F0"]
        )

    result["XYZ_Coreset"] = int(
        method.patch_xyz_lib.shape[0]
    )

    result["RGB_Coreset"] = int(
        method.patch_rgb_lib.shape[0]
    )

    result["Checkpoint_SHA256"] = weight_hash

    pd.DataFrame([result]).to_csv(
        out / "metrics.csv",
        index=False
    )

    print("\n===== FINAL RESULTS =====")

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    success.touch()

    print(f"\n{cls}: CALIBRATION SUCCESS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--classname",
        type=int,
        required=True,
        choices=range(10)
    )

    args = parser.parse_args()

    run(args.classname)
