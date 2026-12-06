import torch

from data.mvtec3d_validation import (
    get_validation_loader
)

expected = {
    "bagel": 22,
    "cable_gland": 23,
    "carrot": 29,
    "cookie": 22,
    "dowel": 34,
    "foam": 27,
    "peach": 42,
    "potato": 33,
    "rope": 33,
    "tire": 29
}

total = 0

for cls, expected_count in expected.items():

    loader = get_validation_loader(cls)

    count = len(loader.dataset)

    assert count == expected_count, (
        cls, count, expected_count
    )

    actual_count = 0

    for sample, mask, label, rgb_path in loader:

        rgb = sample[0]
        xyz = sample[1]
        depth = sample[2]

        assert rgb.shape == (1, 3, 224, 224)
        assert xyz.shape == (1, 3, 224, 224)
        assert depth.shape == (1, 3, 224, 224)

        assert mask.shape == (1, 1, 224, 224)

        assert torch.isfinite(rgb).all()
        assert torch.isfinite(xyz).all()
        assert torch.isfinite(depth).all()

        assert label.item() == 0
        assert torch.count_nonzero(mask).item() == 0

        actual_count += 1

    assert actual_count == count

    total += count

    print(
        f"{cls:15s} "
        f"Samples={count:3d} "
        f"RGB={tuple(rgb.shape)} "
        f"XYZ={tuple(xyz.shape)} "
        f"Mask={tuple(mask.shape)} "
        f"SUCCESS"
    )

assert total == 294

print("\nTotal validation samples:", total)
print("ALL VALIDATION LOADER TESTS PASSED.")
