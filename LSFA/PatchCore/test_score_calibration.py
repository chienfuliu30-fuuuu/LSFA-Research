import numpy as np

from sklearn.metrics import roc_auc_score
from score_calibration import ModalityScoreFusion


rng = np.random.default_rng(0)

# Synthetic normal validation scores.
xyz_val = rng.normal(0.2, 0.05, 100)
rgb_val = rng.normal(4.0, 0.5, 100)

# Synthetic inference scores.
xyz_test = rng.normal(0.3, 0.1, 80)
rgb_test = rng.normal(4.5, 1.0, 80)

labels = np.array([0] * 40 + [1] * 40)

for method in ["zscore", "robust"]:

    print(f"\n===== {method.upper()} =====")

    fusion = ModalityScoreFusion(
        method=method,
        alpha=0.5
    )

    fusion.fit(xyz_val, rgb_val)

    score = fusion.transform(
        xyz_test, rgb_test
    )

    params = fusion.parameters()

    for key, value in params.items():
        print(f"{key}: {value}")

    assert np.isfinite(score).all()

    # Test 1: equivalent linear fusion.
    lam = fusion.effective_lambda()

    linear = xyz_test + lam * rgb_test

    expected = (
        0.5 / params["xyz_scale"]
    ) * (
        linear
        - params["xyz_center"]
        - lam * params["rgb_center"]
    )

    error = np.max(np.abs(score - expected))

    print("Linear reconstruction error:", error)

    np.testing.assert_allclose(
        score,
        expected,
        atol=1e-10,
        rtol=1e-10
    )

    # Test 2: positive scale/offset invariance.
    scaled_fusion = ModalityScoreFusion(
        method=method,
        alpha=0.5
    )

    scaled_fusion.fit(
        10 * xyz_val + 3,
        100 * rgb_val + 5
    )

    scaled_score = scaled_fusion.transform(
        10 * xyz_test + 3,
        100 * rgb_test + 5
    )

    error = np.max(
        np.abs(score - scaled_score)
    )

    print("Scale invariance error:", error)

    np.testing.assert_allclose(
        score,
        scaled_score,
        atol=1e-10,
        rtol=1e-10
    )

    # Test 3: identical ranking/AUROC.
    auc1 = roc_auc_score(labels, score)
    auc2 = roc_auc_score(labels, linear)

    print("Calibrated AUC:", auc1)
    print("Equivalent linear AUC:", auc2)

    assert abs(auc1 - auc2) < 1e-12

    print("SUCCESS")

print("\nALL CALIBRATION TESTS PASSED.")
