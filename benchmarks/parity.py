"""Independent least-squares checks on pairs of observed national series."""

import ast
import csv
import inspect
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq, orth, svdvals
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller

series = defaultdict(list)
with open("benchmarks/gdp.csv") as f:
    for code, year, value in list(csv.reader(f))[1:]:
        series[code].append(np.log(float(value)))
pairs = [("CAN", "USA"), ("AUS", "CHN"), ("FRA", "GBR"), ("BRA", "ARG")]
data = np.array([[series[a], series[b]] for a, b in pairs])
with open("target/pairs.csv", "w") as f:
    print("id,time,y,x", file=f)
    for i, (y, x) in enumerate(data):
        for year, (a, b) in enumerate(zip(y, x), 1960):
            print(i, year, a, b, sep=",", file=f)


def run(name, *options):
    return subprocess.check_output(
        [
            "target/release/panelcoint",
            name,
            "target/pairs.csv",
            "1",
            "3",
            "99",
            "1",
            *options,
        ],
        text=True,
    )


def field(text, key):
    return ast.literal_eval(
        re.search(r"\b" + key + r": (\[[^\]]+\]|[-+.\deE]+)", text)[1]
    )


def fit(y, x):
    b = lstsq(x, y)[0]
    e = y - x @ b
    s = e @ e / (len(y) - len(b))
    return b, e, b[0] / np.sqrt(s * np.linalg.inv(x.T @ x)[0, 0]), s


def hac(e):
    return (e @ e + 2 * sum((1 - j / 4) * (e[j:] @ e[:-j]) for j in range(1, 4))) / len(
        e
    )


errors = []


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)
    errors.extend(np.abs(np.asarray(a) - np.asarray(b)).ravel().tolist())


adf, pp, cadf, lm, trace, maximum, dols, ecm = [], [], [], [], [], [], [], []
avg = data[:, 0].mean(axis=0)
da = np.diff(avg)
llc_y, llc_x, ratios = [], [], []
for y, x in data:
    dy, dx = np.diff(y), np.diff(x)
    controls = np.column_stack([dy[:-1], np.ones(63)])
    lag = y[1:-1]
    sigma = np.sqrt(np.mean(fit(dy[1:], np.column_stack([lag, controls]))[1] ** 2))
    llc_y.extend((dy[1:] - controls @ lstsq(controls, dy[1:])[0]) / sigma)
    llc_x.extend((lag - controls @ lstsq(controls, lag)[0]) / sigma)
    ratios.append(np.sqrt(hac(dy - dy.mean())) / sigma)
    adf.append(fit(dy[1:], np.column_stack([y[1:-1], dy[:-1], np.ones(63)]))[2])
    _, e, tau, s = fit(dy, np.column_stack([y[:-1], np.ones(64)]))
    w = hac(e)
    g = e @ e / 64
    pp.append(
        np.sqrt(g / w) * tau
        - 32 * (w - g) / np.sqrt(w * np.sum((y[:-1] - y[:-1].mean()) ** 2))
    )
    cadf.append(
        fit(
            dy[1:],
            np.column_stack(
                [y[1:-1], avg[1:-1], da[1:], da[:-1], dy[:-1], np.ones(63)]
            ),
        )[2]
    )
    lm.append(np.sum(np.cumsum(y - y.mean()) ** 2) / 65**2 / hac(y - y.mean()))
    controls = np.column_stack([dy[:-1], dx[:-1], np.ones(63)])

    def residual(m, controls=controls):
        return m - controls @ lstsq(controls, m)[0]

    a, b = (
        orth(residual(z))
        for z in [
            np.column_stack([dy[1:], dx[1:]]),
            np.column_stack([y[1:-1], x[1:-1]]),
        ]
    )
    stats = -63 * np.log1p(-(svdvals(a.T @ b) ** 2))
    trace.append(stats.sum())
    maximum.append(stats.max())
    z = np.column_stack([dx[:-2], dx[1:-1], dx[2:], np.ones(62)])
    levels = x[2:-1]
    h = levels - z @ lstsq(z, levels)[0]
    beta, e, _, _ = fit(y[2:-1], np.column_stack([levels, z]))
    dols.append([beta[0], h @ h, hac(e)])
    controls = np.column_stack([x[1:-2], dy[:-2], z])
    level = y[1:-2]
    h = level - controls @ lstsq(controls, level)[0]
    b, e, tau, s = fit(dy[1:-1], np.column_stack([level, controls]))
    shock = e + z[:, :3] @ b[3:6]
    scale = np.sqrt(hac(shock - shock.mean()) / hac(dy[1:-1] - dy[1:-1].mean()))
    ecm.append([tau, b[0] / scale, h @ h, s / scale**2])

root = run("roots")
# LLC (2002) eq. 12, Table 2 interpolated at T_eff = 63.
x = np.array(llc_x)
y = np.array(llc_y)
slope = (x @ y) / (x @ x)
variance = np.mean((y - x * slope) ** 2)
se = np.sqrt(variance / (x @ x))
mu = np.interp(63, [60, 70], [-0.527, -0.524])
sd = np.interp(63, [60, 70], [0.810, 0.798])
check(field(root, "llc_raw"), slope / se)
check(
    field(root, "llc"),
    (slope / se - len(x) * np.mean(ratios) * se * mu / variance) / sd,
)
check(field(root, "adf"), adf)
check(field(root, "pp"), pp)
check(field(root, "hadri"), (sum(lm) - 4 / 6) / np.sqrt(4 / 45))
check(field(run("cips"), "cadf"), cadf)
j = run("johansen")
check(field(j, "trace"), trace)
check(field(j, "max_eigen"), maximum)
beta, h, w = np.array(dols).T
for line, weights in zip(run("dols").splitlines(), [h, h / w, np.ones(4)]):
    check(float(line.split("[")[1].split("]")[0]), np.average(beta, weights=weights))
tau, alpha, h, s = np.array(ecm).T
pooled = np.average(alpha, weights=h)
v = run("ecm")
check(
    [field(v, k) for k in ("g_tau", "g_alpha", "p_tau", "p_alpha")],
    [tau.mean(), 65 * alpha.mean(), pooled * np.sqrt(h.sum() / s.mean()), 65 * pooled],
)
print("SciPy parity passed for ADF, PP, Hadri, CADF, Johansen, DOLS and ECM")


def demean(a):
    return a - a.mean(axis=0)


def covariance(z):
    g = z.T @ z / len(z)
    d = g + sum((1 - lag / 4) * z[lag:].T @ z[:-lag] / len(z) for lag in range(1, 4))
    return g, d, d + d.T - g


def conditional(w):
    return w[0, 0] - w[0, 1] ** 2 / w[1, 1]


fm, stats, short, long = [], [], [], []
for y, x in data:
    dx, dy = (demean(np.diff(z)) for z in (x, y))
    g, _, w = covariance(np.column_stack([dy, dx]))
    short.append(g)
    long.append(w)
    e = demean(y) - demean(x) * (demean(x) @ demean(y)) / (demean(x) @ demean(x))
    _, d, w = covariance(np.column_stack([e[1:], dx]))
    c = w[0, 1] / w[1, 1]
    z = demean(x[1:])
    fm.append(
        [
            (z @ (y[1:] - c * dx) - 64 * (d[0, 1] - c * d[1, 1])) / (z @ z),
            z @ z,
            conditional(w),
        ]
    )
    weight = 1 / hac(dy - dx * (dx @ dy) / (dx @ dx))
    de = np.diff(e)
    h = e[:-1] @ e[:-1]
    v = de - e[:-1] * (e[:-1] @ de) / h
    om = hac(v)
    score = e[:-1] @ de - 32 * (om - v @ v / 64)
    a = e[1:-1] - de[:-1] * (de[:-1] @ e[1:-1]) / (de[:-1] @ de[:-1])
    b, err, tau, _ = fit(de[1:], np.column_stack([e[1:-1], de[:-1]]))
    stats.append(
        [
            weight * h / 64**2,
            weight * score / 64,
            weight * om,
            weight * (a @ a) / 63**2,
            weight * (a @ de[1:]) / 63,
            weight * (err @ err) / 63,
            64 * score / h,
            score / np.sqrt(om * h),
            tau,
        ]
    )
beta, h, w = np.array(fm).T
for line, weights in zip(run("fmols").splitlines(), [h, h / w, np.ones(4)]):
    check(float(line.split("[")[1].split("]")[0]), np.average(beta, weights=weights))
a, b, c, d, e, f, g, h, i = np.sum(stats, axis=0)
v = run("pedroni")
check(
    [
        field(v, k)
        for k in (
            "panel_v",
            "panel_rho",
            "panel_pp",
            "panel_adf",
            "group_rho",
            "group_pp",
            "group_adf",
        )
    ],
    [
        8 / a,
        2 * b / a,
        2 * b / np.sqrt(a * c),
        2 * e / np.sqrt(d * f),
        g / 2,
        h / 2,
        i / 2,
    ],
)
y, x = (z - z.mean(axis=1, keepdims=True) for z in data.transpose(1, 0, 2))
res = y - x * (x * y).sum() / (x * x).sum()
dy = np.diff(res, axis=1)
r = conditional(np.mean(short, axis=0)) / conditional(np.mean(long, axis=0))
_, _, tau, _ = fit(
    dy[:, 1:].ravel(), np.column_stack([res[:, 1:-1].ravel(), dy[:, :-1].ravel()])
)
check(field(run("kao"), "adf"), (tau + np.sqrt(6 * r)) / np.sqrt(0.5 / r + 0.3 * r))
print("SciPy parity passed for FMOLS, seven Pedroni statistics and Kao ADF")

rank0, rank1 = run("ranks").splitlines()
check(field(rank0, "trace"), trace)
for key in ("trace", "max_eigen"):
    check(field(rank1, key), np.subtract(trace, maximum))
model_errors = list(errors)
errors.clear()

# Compare DOLS in levels with the full dummy and dynamic control matrix.
design = np.zeros((4 * 62, 1 + 4 * 4))
dependent = []
for i, (y, x) in enumerate(data):
    dx = np.diff(x)
    sl = slice(i * 62, (i + 1) * 62)
    design[sl, 0] = x[2:-1]
    design[sl, 1 + 4 * i : 5 + 4 * i] = np.column_stack(
        [np.ones(62), dx[:-2], dx[1:-1], dx[2:]]
    )
    dependent.extend(y[2:-1])
dependent = np.asarray(dependent)
full = OLS(dependent, design).fit()
groups = np.repeat(np.arange(4), 62)


def pooled_se(cov):
    return float(
        run("dols", "--cov=" + cov).splitlines()[0].split("se [")[1].strip("]")
    )


for name in ("HC0", "HC1", "HC2", "HC3"):
    check(pooled_se(name.lower()), full.get_robustcov_results(cov_type=name).bse[0])
check(
    pooled_se("crv1"),
    full.get_robustcov_results(cov_type="cluster", groups=groups).bse[0],
)
check(
    pooled_se("hac"),
    full.get_robustcov_results(
        cov_type="hac-panel", groups=groups, maxlags=3, use_correction=False
    ).bse[0],
)
controls = design[:, 1:]
partial = design[:, 0] - controls @ lstsq(controls, design[:, 0])[0]
info = partial @ partial
cr2 = cr3 = 0
for i in range(4):
    take = groups == i
    score = partial[take] @ full.resid[take]
    cr2 += score**2 / (1 - partial[take] @ partial[take] / info)
    leave = lstsq(design[~take], dependent[~take])[0][0]
    cr3 += (leave - full.params[0]) ** 2
check(pooled_se("crv2"), np.sqrt(cr2) / info)
check(pooled_se("crv3"), np.sqrt(3 * cr3 / 4))
for method in ("dols", "fmols"):
    base = run(method).splitlines()
    for choice in (
        "hc0",
        "hc1",
        "hc2",
        "hc3",
        "crv1",
        "crv2",
        "crv3",
        "hac",
        "bootstrap",
    ):
        lines = run(method, "--cov=" + choice).splitlines()
        assert len(lines) == 3
        for before, after in zip(base, lines):
            assert before.split(" se ")[0] == after.split(" se ")[0]
            se = float(after.split("se [")[1].strip("]"))
            assert np.isfinite(se) and se > 0
        if choice == "bootstrap":
            assert lines == run(method, "--cov=" + choice).splitlines()
cov_errors = list(errors)
errors.clear()

options = (
    {"result_object": False}
    if "result_object" in inspect.signature(adfuller).parameters
    else {}
)
for criterion in ("aic", "bic"):
    for lag in (0, 1, 6):
        lines = subprocess.check_output(
            [
                "target/release/panelcoint",
                "adf-" + criterion,
                "target/pairs.csv",
                str(lag),
            ],
            text=True,
        ).splitlines()
        assert len(lines) == len(data)
        for line, (y, _) in zip(lines, data):
            stat, _, used, n, _, ic = adfuller(
                y, maxlag=lag, autolag=criterion, **options
            )
            assert field(line, "lag") == used and field(line, "observations") == n
            check([field(line, "adf"), field(line, "criterion")], [stat, ic])


def summary(values):
    return {"comparisons": len(values), "max_abs_diff": max(values)}


receipt = {
    "scipy_statistics": summary(model_errors),
    "pooled_dols_se": summary(cov_errors),
    "statsmodels_lag_search": summary(errors),
}
Path("target/parity.json").write_text(json.dumps(receipt))
print(receipt)
