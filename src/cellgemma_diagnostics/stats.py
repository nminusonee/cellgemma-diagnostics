"""Exact pure-Python statistical primitives (zero external scipy dependency)."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta I_x(a, b)."""
    max_iter = 300
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t distribution."""
    if df <= 0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    p = betainc_reg(0.5 * df, 0.5, x)
    return max(0.0, min(1.0, p))


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> dict[str, float | int]:
    """Exact paired two-sided Student's t-test on (a - b)."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError(f"Mismatched lengths for paired t-test: {xa.shape} vs {xb.shape}")
    diff = xa - xb
    n = int(diff.size)
    if n < 2:
        return {
            "n": n,
            "df": max(0, n - 1),
            "mean_diff": float(np.mean(diff)) if n == 1 else 0.0,
            "sd_diff": 0.0,
            "se_diff": 0.0,
            "t": 0.0,
            "p": 1.0,
        }
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    if sd_d == 0.0:
        t_stat = 0.0 if mean_d == 0.0 else math.copysign(float("inf"), mean_d)
        p_val = 1.0 if mean_d == 0.0 else 0.0
    else:
        t_stat = mean_d / se_d
        p_val = student_t_two_sided_p(t_stat, n - 1)
    return {
        "n": n,
        "df": n - 1,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "t": t_stat,
        "p": p_val,
    }


def one_sample_t_test(values: Sequence[float], mu0: float = 0.0) -> dict[str, float | int]:
    """Exact one-sample two-sided Student's t-test against mu0."""
    x = np.asarray(values, dtype=float)
    return paired_t_test(x, np.full_like(x, float(mu0)))


def average_ranks(values: Sequence[float]) -> np.ndarray:
    """Compute average ranks (1-based) with proper tie handling."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(x: Sequence[float], y: Sequence[float]) -> dict[str, float | int | None]:
    """Pearson correlation r with exact two-sided Student-t p-value."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape:
        raise ValueError(f"Mismatched lengths: {xa.shape} vs {ya.shape}")
    n = int(xa.size)
    if n < 2:
        return {"n": n, "r": None, "t": None, "p": None}
    dx = xa - np.mean(xa)
    dy = ya - np.mean(ya)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom == 0.0:
        return {"n": n, "r": 0.0, "t": 0.0, "p": 1.0}
    r = float(np.sum(dx * dy) / denom)
    r = max(-1.0, min(1.0, r))
    if n < 3:
        return {"n": n, "r": r, "t": None, "p": None}
    if abs(r) >= 1.0:
        return {"n": n, "r": r, "t": math.copysign(float("inf"), r), "p": 0.0}
    df = n - 2
    t_stat = r * math.sqrt(df / max(1e-300, 1.0 - r * r))
    p_val = student_t_two_sided_p(t_stat, df)
    return {"n": n, "r": r, "t": t_stat, "p": p_val}


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> dict[str, float | int | None]:
    """Spearman rank correlation rho with tie-averaged ranks and t-approx p-value."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size < 2:
        return {"n": int(xa.size), "rho": None, "t": None, "p": None}
    res = pearson_r(average_ranks(xa), average_ranks(ya))
    return {"n": res["n"], "rho": res["r"], "t": res["t"], "p": res["p"]}


def sign_agreement_pct(x: Sequence[float], y: Sequence[float]) -> float:
    """Percentage of pairs with matching sign (zeros counted as matching only zero)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size == 0:
        return 0.0
    agree = np.sign(xa) == np.sign(ya)
    return float(100.0 * np.mean(agree))


def bh_fdr(p_values: Iterable[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values preserving original order."""
    ps = [float(p) for p in p_values]
    m = len(ps)
    if m == 0:
        return []
    indexed = sorted(enumerate(ps), key=lambda kv: kv[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        _, p = indexed[rank_rev]
        val = min(running_min, p * m / rank)
        val = max(0.0, min(1.0, val))
        q_sorted[rank_rev] = val
        running_min = val
    out = [0.0] * m
    for (orig_idx, _), q in zip(indexed, q_sorted):
        out[orig_idx] = q
    return out


def summarize_array(values: Sequence[float]) -> dict[str, float | int]:
    """Compact summary statistics for a numeric array."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }
