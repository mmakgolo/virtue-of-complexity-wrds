"""One-thread float64 rolling ridge grid using the installed SciPy OpenBLAS.

On Windows, run `python -m kmz_accel.native_grid` to prebuild and load the
DLL in .kmz_run/native_libs. The same build runs lazily on first use.
"""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import scipy

import kmz_numeric as reference


SOURCE = Path(__file__).with_suffix(".c")
BUILD_FLAGS = ("-O3", "-march=native", "-ffp-contract=off", "-shared")


@lru_cache(maxsize=1)
def compile_library():
    if os.name != "nt":
        raise RuntimeError("This native grid build targets Windows and MinGW-w64 GCC.")
    compiler = shutil.which("gcc")
    if compiler is None:
        raise RuntimeError("Building the native grid requires MinGW-w64 GCC on PATH.")
    # With -march=native, different processors on a synced project can require
    # different binaries even with the same compiler and source.
    target = subprocess.check_output(
        [compiler, "-march=native", "-Q", "--help=target"], stderr=subprocess.STDOUT)
    version = subprocess.check_output([compiler, "--version"])
    signature = hashlib.sha256(SOURCE.read_bytes() + repr(BUILD_FLAGS).encode()
                               + target + version).hexdigest()[:20]
    cache = SOURCE.parents[1] / ".kmz_run" / "native_libs"
    cache.mkdir(exist_ok=True, parents=True)
    binary = cache / f"grid-{signature}.dll"
    if binary.is_file():
        return binary
    # Distinct worker processes can finish compiling at the same time.
    # Windows rename creates the destination atomically and never overwrites.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "grid.dll"
        subprocess.run([compiler, *BUILD_FLAGS, "-o", str(staged), str(SOURCE)], check=True)
        try:
            staged.rename(binary)
        except FileExistsError:
            pass
    return binary


@lru_cache(maxsize=1)
def load_library():
    binary = compile_library()
    installed = Path(scipy.__file__).resolve().parent.parent / "scipy.libs"
    candidates = sorted(installed.glob("*openblas*.dll"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one OpenBLAS DLL in {installed}; found {candidates}")
    # Invoke the SciPy wheel's LP64 routines, never NumPy's separate ILP64 ABI.
    blas = ctypes.CDLL(str(candidates[0]))
    library = ctypes.CDLL(str(binary))
    library.grid_init.argtypes = [ctypes.c_void_p] * 3
    library.grid_init.restype = None
    library.grid_init(blas.scipy_cblas_dsyrk, blas.scipy_LAPACKE_dsytrd_work,
                      blas.scipy_LAPACKE_dormqr_work)
    library.blas_handle = blas
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    library.grid.argtypes = [ctypes.c_int] * 3 + [integers] + [doubles] * 4
    library.grid.restype = ctypes.c_int
    return library


def native_window_exhibits(features, y, group, T, grid):
    """Compute the same sample-level curves and full endpoint forecast as the reference."""
    if T not in reference.WINDOWS or features.ndim != 2 or len(features) != len(y):
        raise ValueError("Unexpected training window or feature dimensions.")
    grid = np.ascontiguousarray(grid, dtype=np.int32)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if (grid.ndim != 1 or len(grid) == 0 or grid[-1] != features.shape[1]
            or np.shape(group) != y.shape or y.ndim != 1):
        raise ValueError("Unexpected grid, target, or sample-label dimensions.")
    evaluate_grid = load_library().grid
    samples = group[T:]
    sample_sizes = [np.count_nonzero(samples == index) for index in (0, 1)]
    shape = (len(grid), len(reference.PENALTIES))
    draws = [np.empty((count, *shape)) for count in sample_sizes]
    norm_sums = np.zeros((2, *shape))
    cursors = [0, 0]
    endpoint = np.empty(len(samples))
    for i, window in reference._scaled_windows(features, T):
        sample = group[i]
        target = y[i-T:i]
        if sample < 0:
            endpoint[i-T] = reference._last_prediction(window, target)
            continue
        row = draws[sample][cursors[sample]]
        status = evaluate_grid(T, features.shape[1], len(grid), grid, window, target,
                               row, norm_sums[sample])
        if status:
            raise ArithmeticError(f"Native grid failed at row {i}, T={T}, status={status}")
        endpoint[i-T] = row[-1, -1]
        cursors[sample] += 1
    curves = [reference._curve_metrics(y[T:][samples == sample], draws[sample],
                                      norm_sums[sample] / max(1, sample_sizes[sample]))
              for sample in (0, 1)]
    return np.stack(curves), endpoint


if __name__ == "__main__":
    load_library()
    print(compile_library())
