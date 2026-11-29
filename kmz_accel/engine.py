"""Hybrid evaluator for the same paired draws as the float64 reference implementation."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import kmz_numeric as reference


def implementation_id():
    directory = Path(__file__).parent
    digest = sha256()
    for source in sorted(directory.iterdir()):
        if source.is_file() and source.suffix in {".py", ".cl", ".c"}:
            digest.update(source.name.encode() + b"\0" + source.read_bytes())
    return digest.hexdigest()


class HybridDraw:
    """Keep one OpenCL context per worker and preserve the reference PCG64 seed mapping."""

    def __init__(self, X, y, months):
        from .features import ArcFeatures
        from .native_grid import native_window_exhibits

        self.X = X
        self.y = y
        self.gpu = ArcFeatures(len(months), n_inputs=X.shape[1], pairs=reference.MAX_FEATURES // 2)
        self.window_exhibits = native_window_exhibits
        codes = reference._month_codes(months)
        self.group = np.full(len(codes), -1, dtype=int)
        self.group[codes <= 202012] = 0
        self.group[(codes >= 202401) & (codes <= 202512)] = 1

    def __call__(self, seed):
        features = self.gpu.features(self.X, seed)
        result = {}
        for window in reference.WINDOWS:
            curves, predictions = self.window_exhibits(
                features, self.y, self.group, window, reference.feature_grid(window)
            )
            result[f"curve_{window}"] = curves
            result[f"pred_{window}"] = predictions
        del features
        result["drop"] = self.gpu.drop_forecasts(self.X, self.y, seed)
        return result

    def close(self):
        self.gpu.close()
