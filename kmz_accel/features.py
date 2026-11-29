"""Float64 Fourier features and the Figure 11 leave-one-predictor-out refits."""

from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dposv

from .opencl import Device, ptr, uint


class ArcFeatures:
    """Reuse GPU buffers within a worker. Instantiate after worker processes start."""

    def __init__(self, n_months, n_inputs=15, pairs=6000):
        if n_months <= 12 or n_inputs <= 1 or pairs < 1:
            raise ValueError("Expected more than 12 months, two or more inputs and at least one pair.")
        self.n_months = int(n_months)
        self.n_inputs = int(n_inputs)
        self.pairs = int(pairs)
        self.n_features = 2 * self.pairs
        self.cl = Device()
        try:
            source = Path(__file__).with_suffix(".cl").read_text(encoding="utf-8")
            program = self.cl.program(source)
            self._fourier = self.cl.kernel(program, "fourier")
            self._scale = self.cl.kernel(program, "inverse_sd")
            self._gram = self.cl.kernel(program, "window_grams")
            self._x = self.cl.buf(self.n_months * self.n_inputs * 8)
            self._w = self.cl.buf(self.pairs * self.n_inputs * 8)
            self._f = self.cl.buf(self.n_months * self.n_features * 8)
            self._inv = self.cl.buf((self.n_months - 12) * self.n_features * 8)
            self._grams = self.cl.buf((self.n_months - 12) * 13 * 13 * 8)
        except BaseException:
            self.close()
            raise

    def _signals(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_months or not 1 <= x.shape[1] <= self.n_inputs:
            raise ValueError("Signal dimensions do not match the allocated GPU buffers.")
        return x

    def _generate(self, x, weights):
        self.cl.write(self._x, x)
        self.cl.write(self._w, weights)
        self.cl.run(self._fourier, [ptr(self._x), ptr(self._w), ptr(self._f),
                                   uint(x.shape[1]), uint(self.pairs)], (self.pairs, self.n_months))

    def _weights(self, predictors, seed):
        w = np.random.default_rng(seed).standard_normal((self.pairs, predictors))
        return np.ascontiguousarray(w.T)

    def features(self, X, seed):
        """Return the same nested cosine/sine feature order used in kmz_numeric."""
        x = self._signals(X)
        self._generate(x, self._weights(x.shape[1], seed))
        out = np.empty((self.n_months, self.n_features), dtype=np.float64)
        self.cl.read(self._f, out)
        return out

    def drop_forecasts(self, X, y, seed):
        """Compute every 12-month omission path using the paper's z=1,000 ridge."""
        x = self._signals(X)
        y = np.ascontiguousarray(y, dtype=np.float64)
        if y.shape != (self.n_months,) or x.shape[1] < 2:
            raise ValueError("Expected one target per month and at least two predictors.")
        n = self.n_months - 12
        # Reinitializing PCG64 with the same seed and reduced input count
        # produces the same weight matrix for each separate omission in the CPU code.
        weights = self._weights(x.shape[1] - 1, seed)
        out = np.empty((x.shape[1], n), dtype=np.float64)
        grams = np.empty((n, 13, 13), dtype=np.float64)
        for j in range(x.shape[1]):
            reduced = np.ascontiguousarray(np.delete(x, j, axis=1))
            self._generate(reduced, weights)
            self.cl.run(self._scale, [ptr(self._f), ptr(self._inv), uint(self.n_months),
                                     uint(self.n_features)], (self.n_features,))
            self.cl.run(self._gram, [ptr(self._f), ptr(self._inv), ptr(self._grams),
                                    uint(self.n_features)], (640, n), (64, 1))
            self.cl.read(self._grams, grams)
            for m, gram in enumerate(grams):
                train = np.array(gram[:12, :12], order="F")
                train.flat[::13] += 12 * 1000.
                _, solution, info = dposv(train, y[m:m+12], lower=1, overwrite_a=1)
                if info:
                    raise ArithmeticError(f"Ridge solve failed for omission {j}, month {m}, INFO={info}")
                out[j, m] = gram[12, :12] @ solution
        if not np.isfinite(out).all():
            raise ArithmeticError("A GPU omission forecast is nonfinite.")
        return out

    def close(self):
        self.cl.close()
