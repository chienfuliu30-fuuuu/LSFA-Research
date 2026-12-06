import numpy as np


class ScoreCalibrator:

    def __init__(self, method="zscore", eps=1e-12):

        if method not in ("zscore", "robust"):
            raise ValueError(f"Unknown method: {method}")

        self.method = method
        self.eps = eps
        self.center = None
        self.scale = None

    def fit(self, scores):

        scores = np.asarray(
            scores, dtype=np.float64
        )

        if scores.ndim != 1 or len(scores) < 2:
            raise ValueError("Expected at least two scores")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite calibration scores")

        if self.method == "zscore":

            self.center = float(scores.mean())
            self.scale = float(scores.std(ddof=0))

        elif self.method == "robust":

            self.center = float(np.median(scores))

            mad = np.median(
                np.abs(scores - self.center)
            )

            self.scale = float(1.4826 * mad)

        if not np.isfinite(self.scale):
            raise ValueError("Invalid calibration scale")

        if self.scale <= self.eps:
            raise ValueError(
                "Degenerate calibration scale. "
                "Inspect validation score distribution."
            )

        return self

    def transform(self, scores):

        if self.center is None or self.scale is None:
            raise RuntimeError("Calibrator is not fitted")

        scores = np.asarray(
            scores, dtype=np.float64
        )

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite input scores")

        return (
            scores - self.center
        ) / self.scale


class ModalityScoreFusion:

    def __init__(self, method="zscore", alpha=0.5):

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")

        self.method = method
        self.alpha = alpha

        self.xyz_calibrator = ScoreCalibrator(method)
        self.rgb_calibrator = ScoreCalibrator(method)

    def fit(self, xyz_normal, rgb_normal):

        xyz_normal = np.asarray(xyz_normal)
        rgb_normal = np.asarray(rgb_normal)

        if xyz_normal.shape != rgb_normal.shape:
            raise ValueError("Unpaired validation scores")

        self.xyz_calibrator.fit(xyz_normal)
        self.rgb_calibrator.fit(rgb_normal)

        return self

    def transform(self, xyz_scores, rgb_scores):

        zx = self.xyz_calibrator.transform(xyz_scores)
        zr = self.rgb_calibrator.transform(rgb_scores)

        if zx.shape != zr.shape:
            raise ValueError("Unpaired inference scores")

        return (
            self.alpha * zx
            + (1 - self.alpha) * zr
        )

    def effective_lambda(self):

        if self.alpha == 0:
            return float("inf")

        return (
            (1 - self.alpha) / self.alpha
            * self.xyz_calibrator.scale
            / self.rgb_calibrator.scale
        )

    def parameters(self):

        return {
            "method": self.method,
            "alpha": self.alpha,
            "xyz_center": self.xyz_calibrator.center,
            "xyz_scale": self.xyz_calibrator.scale,
            "rgb_center": self.rgb_calibrator.center,
            "rgb_scale": self.rgb_calibrator.scale,
            "effective_lambda": self.effective_lambda()
        }
