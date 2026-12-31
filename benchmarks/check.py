"""Local, in-process benchmarks. Only the drivers start subprocesses."""

import csv
import datetime
import gzip
import hashlib
import inspect
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
import statsmodels
from scipy.linalg.blas import dsyrk
from statsmodels.tsa.stattools import adfuller


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    content = Path(path).read_bytes()
    if (
        digest(content) != expected
        or expected not in Path("data/MANIFEST.md").read_text()
    ):
        raise ValueError(f"Checksum mismatch for {path}")
    return expected


gdp = "benchmarks/gdp.csv"
daily = "data/ff49_daily_2000_2026.csv.gz"
hashes = {
    gdp: verified(
        gdp, "35bb6998840f5e17a1fd0e2c5dfc847bc250f36d7863683dc0b277396a746d0e"
    ),
    daily: verified(
        daily, "7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817"
    ),
}
uncompressed = digest(gzip.decompress(Path(daily).read_bytes()))
assert (
    uncompressed == "b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951"
)
hashes["uncompressed_csv"] = uncompressed
with open(gdp) as f:
    codes, years, values = zip(*list(csv.reader(f))[1:])
assert len(set(codes)) == 149 and list(codes) == sorted(codes)
assert list(map(int, years)) == list(range(1960, 2025)) * 149
levels = np.array(values, float).reshape(149, 65)
assert np.all(levels > 0)
changes = np.diff(np.log(levels), axis=1)
changes -= changes.mean(axis=1, keepdims=True)
changes /= np.linalg.norm(changes, axis=1, keepdims=True)
indices = np.tril_indices(len(changes), -1)
scale = np.sqrt(changes.shape[1] / len(indices[0]))

with gzip.open(daily, "rt") as f:
    names = next(csv.reader(f))[1:]
raw = np.loadtxt(daily, delimiter=",", skiprows=1)
assert raw.shape == (6748, 50) and np.isfinite(raw).all()
assert np.all(np.diff(raw[:, 0]) > 0)
assert raw[0, 0] == 20000103 and raw[-1, 0] == 20261030
returns = raw[:, 1:].T.copy()
window = 252
tol = 1e-10


def dependence(x):
    rho = dsyrk(1.0, x.T, trans=1, lower=1)[indices]
    return np.array([rho.sum() * scale, (rho @ rho) * x.shape[1]])


def rolling(x):
    n = window - 1

    def sums(a):
        cumulative = np.cumsum(a, axis=1)
        cumulative[:, n:] -= cumulative[:, :-n]
        return cumulative[:, n - 1 :]

    s = sums(x)
    centered = sums(x * x) - s * s / n
    xx = centered[:, :-1]
    xy = sums(x[:, 1:] * x[:, :-1]) - s[:, 1:] * s[:, :-1] / n
    return (xy - xx) * np.sqrt((n - 2) / (xx * centered[:, 1:] - xy * xy))


def python_samples(kernel, x, iters):
    samples = []
    for batch in range(12):
        start = time.perf_counter_ns()
        for _ in range(iters):
            values = kernel(x)
        elapsed = (time.perf_counter_ns() - start) / iters / 1e6
        if batch >= 3:
            samples.append(elapsed)
    return samples, values.ravel()


def native_samples(binary, t, w, iters):
    samples = output(binary, str(t), str(w), str(iters)).splitlines()
    return [float(v) / 1e6 for v in samples], np.fromfile("target/output.bin")


def measure(x, w, iters, python_kernel):
    x.tofile("target/rows.bin")
    measurements = {}
    for engine, binary in [
        ("Rust", "target/release/kernel"),
        ("Clang", "target/reference"),
        ("NumPy" if w else "SciPy DSYRK", None),
    ]:
        times, values = (
            native_samples(binary, x.shape[1], w, iters)
            if binary
            else python_samples(python_kernel, x, iters)
        )
        assert len(times) == 9 and min(times) > 0
        if engine == "Rust":
            rust = values
        np.testing.assert_allclose(values, rust, atol=tol, rtol=0, equal_nan=False)
        if binary:
            assert values.tobytes() == rust.tobytes()
        median = statistics.median(times)
        measurements[engine] = {
            "samples_ms": times,
            "median_ms": median,
            "rust_speedup": median / measurements["Rust"]["median_ms"]
            if engine != "Rust"
            else 1,
            "max_abs_diff_vs_rust": float(np.max(np.abs(values - rust))),
            "output_sha256": digest(values.tobytes()),
            "checksum": float(values.mean()) if w else values.tolist(),
        }
    return {
        "shape": list(x.shape),
        "input_sha256": digest(x.tobytes()),
        "window": w or None,
        "iterations_per_sample": iters,
        "outputs": int(rust.size),
        "measurements": measurements,
    }, rust


host = {
    "os": platform.platform(),
    "cpu": platform.processor() or platform.machine(),
    "logical_cores": os.cpu_count(),
}
if platform.system() == "Darwin":
    host.update(
        cpu=output("sysctl", "-n", "machdep.cpu.brand_string"),
        physical_cores=int(output("sysctl", "-n", "hw.physicalcpu")),
        ram_bytes=int(output("sysctl", "-n", "hw.memsize")),
    )
result = {
    "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "host": host,
    "sha256": hashes,
    "versions": {
        "rust": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "rscript": shutil.which("Rscript"),
    },
    "rustflags": os.environ["RUSTFLAGS"],
    "clang_flags": os.environ["CLANG_FLAGS"],
    "rayon_threads": int(os.environ["RAYON_NUM_THREADS"]),
    "scheduling": "rolling by unit, Rayon and "
    + ("dispatch_apply_f" if platform.system() == "Darwin" else "pthreads"),
    "warmup_batches": 3,
    "samples": 9,
    "absolute_tolerance": tol,
    "workloads": {},
}
# Exact centered cross-products on the source return grid, in basis points.
grid = np.rint(returns * 10000).astype(np.int64)
np.testing.assert_array_equal(grid / 10000, returns)
t = grid.shape[1]
cross = t * (grid @ grid.T) - np.outer(grid.sum(axis=1), grid.sum(axis=1))
diagonal = cross.diagonal().tolist()
numerators = [
    (int(cross[i, j]), diagonal[i] * diagonal[j])
    for i in range(len(names))
    for j in range(i)
]
reference = np.array(
    [
        math.fsum(c / math.sqrt(d) for c, d in numerators)
        * math.sqrt(t / len(numerators)),
        math.fsum(c * c / d for c, d in numerators) * t,
    ]
)
reported = output("target/release/panelcoint", "cd", daily, "--wide")
observed = np.array(
    [
        float(re.search(r"\b" + key + r": ([-+.\deE]+)", reported)[1])
        for key in ("cd", "lm")
    ]
)
np.testing.assert_allclose(observed, reference, rtol=0, atol=tol)
result["industry_dependence"] = {
    "pairs": len(numerators),
    "cd": observed[0],
    "lm": observed[1],
    "max_abs_diff": float(np.max(abs(observed - reference))),
}
workloads = result["workloads"]
workloads["GDP CD / LM"], pairs = measure(changes, 0, 200, dependence)
# Match the eight independent accumulators and pair order separately from BLAS.
products = (changes[indices[0]] * changes[indices[1]]).reshape(-1, 8, 8)
lanes = np.add.accumulate(products, axis=1)[:, -1, :]
rho = np.add.accumulate(lanes, axis=1)[:, -1]


def compensated(terms):
    value = error = 0.0
    for x in terms:
        corrected = x - error
        total = value + corrected
        error = (total - value) - corrected
        value = total
    return value


ordered = np.array([compensated(rho) * scale, compensated(rho * rho) * 64])
assert ordered.tobytes() == pairs.tobytes()
result["ordered_numpy_hex"] = [v.hex() for v in ordered]
workloads["Industry rolling DF"], stats = measure(returns, window, 40, rolling)
stats = stats.reshape(len(names), -1)
# Independent regression checks include both ends and a rebase boundary.
errors = []
options = (
    {"result_object": False}
    if "result_object" in inspect.signature(adfuller).parameters
    else {}
)
for unit, series in enumerate(returns):
    for start in [0, 1023, 1024, stats.shape[1] - 1]:
        check = adfuller(
            series[start : start + window], maxlag=0, autolag=None, **options
        )[0]
        errors.append(abs(check - stats[unit, start]))
assert max(errors) <= tol
result["statsmodels_df"] = {"comparisons": len(errors), "max_abs_diff": max(errors)}
result["model_parity"] = json.loads(Path("target/parity.json").read_text())
rows = [
    "| Workload | Engine | Median ms | Rust speedup | Max absolute difference vs Rust |",
    "|---|---|---:|---:|---:|",
]
for label, workload in workloads.items():
    for engine, row in workload["measurements"].items():
        rows.append(
            f"| {label} | {engine} | {row['median_ms']:.6f} | {row['rust_speedup']:.2f}× | {row['max_abs_diff_vs_rust']:.3g} |"
        )
empirical = ["| Industry | First window DF t | Last window DF t |", "|---|---:|---:|"]
result["empirical"] = {}
for name in ["Agric", "Oil", "Banks", "Softw"]:
    first, last = stats[names.index(name), [0, -1]]
    result["empirical"][name] = [first, last]
    empirical.append(f"| {name} | {first:.6f} | {last:.6f} |")
result["session_endpoints"] = raw[[0, window - 1, -window, -1], 0].astype(int).tolist()
readme = Path("README.md")
text = readme.read_text()
for tag, table in [("measurements", rows), ("empirical", empirical)]:
    before, rest = text.split(f"<!-- {tag} -->")
    _, after = rest.split(f"<!-- end {tag} -->")
    text = (
        before
        + f"<!-- {tag} -->\n\n"
        + "\n".join(table)
        + f"\n\n<!-- end {tag} -->"
        + after
    )
Path("benchmarks/results.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
readme.write_text(text)
print("\n".join(rows + empirical))
print("Session endpoints", result["session_endpoints"])
