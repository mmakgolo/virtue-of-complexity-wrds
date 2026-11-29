"""Rolling float64 estimators for Kelly, Malamud and Zhou's market-timing exhibits."""

import numpy as np
import pandas as pd
from scipy.linalg.lapack import dormqr, dposv, dptsv, dsytrd


WINDOWS = (12, 60, 120)
PENALTIES = 10.0 ** np.arange(-3, 4)
MAX_FEATURES = 12_000
CURVE_COLUMNS = ("BETA_NORM2", "R2", "MEAN", "VOL", "SR", "ALPHA", "IR", "T_ALPHA")


def feature_grid(T):
    """Effective even feature counts in the replication package's MATLAB grid."""
    nominal = np.r_[2, np.arange(5, T-4, T//10), np.arange(T-4, T+5, 2),
                    np.arange(T+5, 30*T+1, T//2),
                    np.arange(31*T, MAX_FEATURES, 10*T), MAX_FEATURES]
    return np.unique(2 * (nominal // 2))


def rff_features(X, seed):
    """Nested cosine/sine pairs with bandwidth 2 and the notebook's PCG64 draws."""
    weights = np.random.default_rng(seed).standard_normal((MAX_FEATURES//2, X.shape[1]))
    phase = 2.0 * (X @ weights.T)
    features = np.empty((len(X), MAX_FEATURES), dtype=np.float64)
    np.cos(phase, out=features[:, 0::2])
    np.sin(phase, out=features[:, 1::2])
    return features


def linear_forecasts(X, y, T):
    """One-step linear ridgeless and z=1,000 forecasts, starting at row T."""
    forecasts = np.empty((len(y)-T, 2))
    for i in range(T, len(y)):
        train = X[i-T:i]
        scale = train.std(axis=0, ddof=1)
        if np.any(scale <= 0):
            raise ValueError(f"Constant linear predictor in window ending at row {i-1}")
        u, s, vt = np.linalg.svd(train / scale, full_matrices=False)
        cutoff = max(train.shape) * np.finfo(float).eps * s[0]
        inverse = np.divide(1., s, out=np.zeros_like(s), where=s > cutoff)
        weights = ((X[i] / scale) @ vt.T) * (u.T @ y[i-T:i])
        forecasts[i-T] = [weights @ inverse, weights @ (s / (s*s + 1000*T))]
    return forecasts


def _shifted_ridge(gram, rhs, test, shifts, dual):
    """Compute all predictions and coefficient norms for one training set."""
    n = len(rhs)
    if n < 32:
        eigenvalues, basis = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0.)
        response = rhs @ basis
        inv = 1. / (eigenvalues[:, None] + shifts)
        norm_weights = response*response
        if dual:
            norm_weights *= eigenvalues
        return ((test @ basis)*response) @ inv, norm_weights @ (inv*inv)

    # Q' G Q = H tridiagonal. All seven shifts have the same orthogonal Q.
    # For lower-storage DSYTRD, its Householder reflectors act on rows 1:n.
    packed, diagonal, offdiag, tau, info = dsytrd(gram, lower=1, lwork=32*n)
    if info:
        raise ArithmeticError(f"DSYTRD failed, INFO={info}")
    projected = np.column_stack((rhs, test))
    rotated, _, info = dormqr("L", "T", packed[1:, :-1], tau, projected[1:], lwork=64)
    if info:
        raise ArithmeticError(f"DORMQR failed, INFO={info}")
    projected[1:] = rotated
    solution = np.empty((n, len(shifts)))
    for j, shift in enumerate(shifts):
        _, _, solution[:, j], info = dptsv(diagonal + shift, offdiag, projected[:, 0],
                                            overwrite_d=1)
        if info:
            raise ArithmeticError(f"Positive ridge system failed, INFO={info}")
    squared = solution*solution
    if dual:
        # beta = A' Q solution, so ||beta||² = solution' H solution.
        norms = diagonal @ squared + 2. * (offdiag @ (solution[:-1]*solution[1:]))
    else:
        norms = squared.sum(axis=0)
    return projected[:, 1] @ solution, np.maximum(norms, 0.)


def _scaled_windows(features, T):
    """Yield train and test rows divided by each column's trailing training SD."""
    for i in range(T, len(features)):
        train = features[i-T:i]
        if (i-T) % 100 == 0:
            sums = train.sum(axis=0)
            squares = np.einsum("ij,ij->j", train, train)
        variance = (squares - sums*sums/T) / (T-1)
        if np.any(variance <= 0):
            variance = train.var(axis=0, ddof=1)
            if np.any(variance <= 0):
                raise ValueError(f"Constant random feature in window ending at row {i-1}")
        yield i, features[i-T:i+1] / np.sqrt(variance)
        new, old = features[i], features[i-T]
        sums += new - old
        squares += new*new - old*old


def _last_prediction(window, target):
    """Direct dual ridge for the P=12,000, z=1,000 endpoint."""
    T = len(target)
    gram = window @ window.T
    training = np.array(gram[:T, :T], order="F")
    training.flat[::T+1] += T*1000.
    _, solution, info = dposv(training, target, lower=1, overwrite_a=1)
    if info:
        raise ArithmeticError(f"Dense ridge solve failed, INFO={info}")
    return gram[T, :T] @ solution


def _curve_metrics(actual, forecasts, mean_norm):
    """Score each feature count and penalty for one evaluation sample."""
    actual = np.asarray(actual)
    n = len(actual)
    stats = np.full((*mean_norm.shape, len(CURVE_COLUMNS)), np.nan)
    if n < 3:
        return stats
    realized = actual[:, None, None]
    timing = realized * forecasts
    mean = timing.mean(axis=0)
    vol = timing.std(axis=0, ddof=1)
    centered = actual - actual.mean()
    sxx = centered @ centered
    beta = np.einsum("i,ijk->jk", centered, timing) / sxx
    alpha = mean - beta*actual.mean()
    residual = timing - mean - centered[:, None, None]*beta
    rss = np.einsum("ijk,ijk->jk", residual, residual)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1. - (realized-forecasts).var(axis=0, ddof=1)/actual.var(ddof=1)
        sr = np.sqrt(12.)*mean/vol
        ir = np.sqrt(12.)*alpha/np.sqrt(rss/(n-1))
        t_alpha = alpha/np.sqrt(rss/(n-2)*(1./n+actual.mean()**2/sxx))
    return np.stack((mean_norm, r2, mean, vol, sr, alpha, ir, t_alpha), axis=-1)


def _window_exhibits(features, y, group, T, grid):
    """Per-seed curves in each scored sample and the entire timing position path."""
    shifts = T * PENALTIES
    shape = (len(grid), len(shifts))
    oos = group[T:]
    sample_sizes = [np.count_nonzero(oos == s) for s in (0, 1)]
    draws = [np.empty((n, *shape)) for n in sample_sizes]
    norm_sums = np.zeros((2, *shape))
    cursors = [0, 0]
    endpoint = np.empty(len(oos))
    for i, window in _scaled_windows(features, T):
        sample = group[i]
        target = y[i-T:i]
        if sample < 0:
            endpoint[i-T] = _last_prediction(window, target)
            continue
        row = draws[sample][cursors[sample]]
        norms = norm_sums[sample]
        gram = np.zeros((T+1, T+1))
        left = 0
        for j, p in enumerate(grid):
            if p < T:
                A = window[:T, :p]
                prediction, norm = _shifted_ridge(A.T @ A, target @ A, window[T, :p],
                                                   shifts, dual=False)
            else:
                block = window[:, left:p]
                gram += block @ block.T
                left = p
                prediction, norm = _shifted_ridge(gram[:T, :T], target, gram[T, :T],
                                                   shifts, dual=True)
            row[j] = prediction
            norms[j] += norm
        endpoint[i-T] = row[-1, -1]
        cursors[sample] += 1
    curves = [_curve_metrics(y[T:][oos == s], draws[s], norm_sums[s]/max(1, sample_sizes[s]))
              for s in (0, 1)]
    return np.stack(curves), endpoint


def _month_codes(months):
    if isinstance(months, pd.PeriodIndex):
        return months.year.to_numpy()*100 + months.month.to_numpy()
    dates = np.asarray(months)
    if dates.dtype.kind in "iu":
        return dates
    parsed = pd.to_datetime(dates.astype(str))
    return parsed.year.to_numpy()*100 + parsed.month.to_numpy()


def evaluate_draw(X, y, months, seed):
    """Return individual-seed contributions for Table I and Figures 7–11.

    Curves have dimensions evaluation period, feature count, ridge penalty and
    statistic. Periods are original (through December 2020) and holdout
    (January 2024–December 2025). Each pred array and each leave-one-out row
    contains all forecasts from its first eligible origin, including 2021–23.
    Set BLAS threads to one per worker when running seeds in parallel.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    codes = _month_codes(months)
    if X.shape != (len(y), 15) or y.shape != (len(codes),) or len(y) <= max(WINDOWS):
        raise ValueError("Expected 15 aligned predictors and more than 120 monthly returns")
    group = np.full(len(y), -1, dtype=int)
    group[codes <= 202012] = 0
    group[(codes >= 202401) & (codes <= 202512)] = 1
    features = rff_features(X, seed)
    result = {}
    for T in WINDOWS:
        curves, pred = _window_exhibits(features, y, group, T, feature_grid(T))
        result[f"curve_{T}"] = curves
        result[f"pred_{T}"] = pred
    del features
    T = 12
    drop = np.empty((X.shape[1], len(y)-T))
    for j in range(X.shape[1]):
        reduced = rff_features(np.delete(X, j, axis=1), seed)
        for i, window in _scaled_windows(reduced, T):
            drop[j, i-T] = _last_prediction(window, y[i-T:i])
        del reduced
    result["drop"] = drop
    return result
