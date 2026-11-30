"""Small, dependency-free statistics helpers (standard library only).

Everything here is seeded so that re-running the analysis reproduces the same
confidence intervals and p-values bit for bit.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs: Sequence[float]) -> float:
    return percentile(xs, 50)


def percentile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed exactly."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(k + 1))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar / sign-test p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(min(b, c), n, 0.5))


def bootstrap_ci(xs: Sequence[float], stat: Callable[[Sequence[float]], float] = mean,
                 n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
                 ) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for `stat` over `xs`."""
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    stats = []
    for _ in range(n_boot):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        stats.append(stat(sample))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def signflip_p(diffs: Sequence[float], n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test on the mean of `diffs`.

    Under the null (the two conditions are exchangeable within each pair) each
    paired difference is equally likely to carry either sign.
    """
    d = [x for x in diffs if x != 0]
    if not d:
        return 1.0
    obs = abs(sum(d))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        if abs(s) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def describe(xs: Sequence[float]) -> dict:
    """Summary statistics used throughout the reports."""
    n = len(xs)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean": mean(xs),
        "median": median(xs),
        "p90": percentile(xs, 90),
        "max": max(xs),
        "frac_zero": sum(1 for x in xs if x == 0) / n,
    }


def fmt_pct(k: int, n: int) -> str:
    """'k/n (xx.x%, 95% CI lo-hi)' using a Wilson interval."""
    if n == 0:
        return "0/0 (n/a)"
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f})"


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


# --------------------------------------------------------------------------
# Two-group comparisons (used by pruning_analysis.py)
# --------------------------------------------------------------------------

def perm_test_mean_diff(x: Sequence[float], y: Sequence[float], n_perm: int = 10000,
                        seed: int = 0) -> float:
    """Two-sided permutation test for a difference in means between two independent groups."""
    if not x or not y:
        return float("nan")
    obs = abs(mean(x) - mean(y))
    pool = list(x) + list(y)
    nx = len(x)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(mean(pool[:nx]) - mean(pool[nx:])) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def bootstrap_diff_ci(x: Sequence[float], y: Sequence[float], n_boot: int = 5000,
                      alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for mean(x) - mean(y), resampling each group independently."""
    if not x or not y:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    nx, ny = len(x), len(y)
    diffs = []
    for _ in range(n_boot):
        mx = sum(x[rng.randrange(nx)] for _ in range(nx)) / nx
        my = sum(y[rng.randrange(ny)] for _ in range(ny)) / ny
        diffs.append(mx - my)
    diffs.sort()
    return (diffs[int((alpha / 2) * n_boot)], diffs[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


def chi2_stat(labels: Sequence[int], cats: Sequence[str]) -> float:
    """Pearson chi-square statistic for a 2 x k table (labels are 0/1)."""
    n = len(labels)
    n1 = sum(labels)
    n0 = n - n1
    stat = 0.0
    for c in set(cats):
        tot = sum(1 for k in cats if k == c)
        o1 = sum(1 for l, k in zip(labels, cats) if k == c and l == 1)
        e1 = tot * n1 / n
        e0 = tot * n0 / n
        if e1 > 0:
            stat += (o1 - e1) ** 2 / e1
        if e0 > 0:
            stat += ((tot - o1) - e0) ** 2 / e0
    return stat


def perm_test_categorical(labels: Sequence[int], cats: Sequence[str], n_perm: int = 5000,
                          seed: int = 0) -> float:
    """Permutation p-value for independence between a 0/1 label and a category."""
    obs = chi2_stat(labels, cats)
    rng = random.Random(seed)
    lab = list(labels)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(lab)
        if chi2_stat(lab, cats) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa between two binary raters."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa_ci(a: Sequence[bool], b: Sequence[bool], n_boot: int = 3000,
                       seed: int = 0) -> tuple[float, float]:
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    ks = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(cohens_kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort()
    return (ks[int(0.025 * n_boot)], ks[min(n_boot - 1, int(0.975 * n_boot))])
