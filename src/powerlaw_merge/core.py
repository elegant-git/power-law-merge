"""Recover one merged order from two rank-ordered lists whose counts were removed.

Input is two lists of distinct items, most frequent first. The method assumes
that both were sampled from one distribution that is close to a power law,
p(r) ~ r**-alpha, and that one sample is much larger than the other.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammainc


@dataclass(frozen=True)
class InclusionFit:
    """Expected count in the small sample at large-list rank r: kappa * r**-alpha."""

    alpha: float
    kappa: float


@dataclass(frozen=True)
class MergeResult:
    items: list            # merged order, most frequent first
    weights: np.ndarray    # internal sorting weights, same order; not count estimates
    alpha: float           # exponent from the inclusion curve
    size_ratio: float      # tokens in large / tokens in small (given or estimated)


def fit_inclusion(large: Sequence[Hashable], small: Sequence[Hashable],
                  head_fraction: float = 0.25) -> InclusionFit:
    """Estimate the exponent from which large-list items appear in the small list.

    Under Poisson sampling, P(item at rank r is in small) = 1 - exp(-kappa r**-alpha),
    so log(-log(1 - P)) is linear in log r with slope -alpha. Only presence and
    absence are used, never a count. The fit uses the top `head_fraction` of the
    large list, because ranks below that are mostly ties in arbitrary order.
    """
    if not 0 < head_fraction <= 1:
        raise ValueError("head_fraction must be in (0, 1]")
    n = max(10, int(len(large) * head_fraction))
    members = set(small)
    present = np.array([w in members for w in large[:n]])
    if len(present) < 10 or present.all() or not present.any():
        raise ValueError("inclusion curve has no transition: the lists are too short, "
                         "too similar in size, or do not overlap")
    x = np.log(np.arange(1, len(present) + 1))
    centre = x.mean()

    def loss(theta):
        a, b = theta
        eta = np.clip(b - a * (x - centre), -30, 5)
        lam = np.exp(eta)
        nll = lam[~present].sum() - np.log(-np.expm1(-lam[present])).sum()
        return nll

    best = minimize(loss, [1.0, 0.0], method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
    a, b = best.x
    if not best.success or a <= 0:
        raise ValueError("inclusion curve does not decrease with rank")
    return InclusionFit(float(a), float(np.exp(b + a * centre)))


class _Model:
    """Poisson sampling from p(r) ~ r**-alpha with a finite vocabulary."""

    MAX_LOG_VOCABULARY = np.log(1e9)

    def __init__(self, alpha: float, vocabulary: float):
        # Every rank up to 2000, then a log-spaced midpoint rule for the tail.
        head = np.arange(1, min(vocabulary, 2000.0) + 1)
        if vocabulary > head[-1] + 1:
            edges = np.geomspace(head[-1] + 0.5, vocabulary + 0.5, 600)
            r = np.concatenate([head, np.sqrt(edges[1:] * edges[:-1])])
            self.weight = np.concatenate([np.ones(len(head)), np.diff(edges)])
        else:
            r, self.weight = head, np.ones(len(head))
        self.alpha, self.vocabulary = alpha, vocabulary
        self.shape = r ** -alpha
        self.norm = float(self.weight @ self.shape)     # tokens = kappa * norm

    def distinct(self, kappa: float) -> float:
        return float(self.weight @ -np.expm1(-kappa * self.shape))

    def kappa_for_distinct(self, distinct: float) -> float:
        f = lambda lk: self.distinct(np.exp(lk)) - distinct
        return float(np.exp(brentq(f, -30, 200)))

    def counts(self, kappa: float, length: int, exact_below: int = 60) -> np.ndarray:
        """Expected count at each observed rank.

        The number of items seen at least n times is a sum of Poisson tails, and
        inverting it gives the count at a rank, ties included. High counts have
        little sampling noise and use the power law directly.
        """
        k = np.arange(1, length + 1)
        n = np.arange(1, exact_below + 1)
        at_least = np.array([self.weight @ gammainc(m, kappa * self.shape) for m in n])
        low = np.searchsorted(-at_least, -(k - 0.5), side="right")
        smooth = kappa * k ** -self.alpha
        return np.maximum(1.0, np.where(low >= exact_below, np.maximum(smooth, exact_below), low))


def _solve_vocabulary(f, smallest: float) -> float:
    """Root of an increasing f(vocabulary), or the nearest limit if there is none."""
    lo, hi = np.log(smallest), _Model.MAX_LOG_VOCABULARY
    if f(np.exp(lo)) >= 0:
        return float(np.exp(lo))
    if f(np.exp(hi)) <= 0:
        return float(np.exp(hi))
    return float(np.exp(brentq(lambda v: f(np.exp(v)), lo, hi, xtol=1e-4)))


def _curve_known_size(alpha: float, length: int, tokens: float) -> np.ndarray:
    if tokens <= length:
        raise ValueError("a sample needs more tokens than distinct items")

    def excess(v):
        m = _Model(alpha, v)
        return m.distinct(tokens / m.norm) - length

    m = _Model(alpha, _solve_vocabulary(excess, length * 1.001))
    curve = m.counts(tokens / m.norm, length)
    return curve * tokens / curve.sum()


def merge(large: Sequence[Hashable], small: Sequence[Hashable],
          large_size: float | None = None, small_size: float | None = None,
          head_fraction: float = 0.25) -> MergeResult:
    """Merge two count-free ranked lists into one order.

    Items are sorted by the sum of their expected counts in the two samples. Those
    sums only serve as sorting weights and should not be read as count estimates.

    Pass both token totals when they are known. Without them, the scale comes from
    the lists alone: the inclusion curve gives alpha and the small sample's scale,
    the small list's length then gives the vocabulary, and the large list's length
    gives the large sample's scale.
    """
    for name, items in (("large", large), ("small", small)):
        if len(set(items)) != len(items):
            raise ValueError(f"{name} contains duplicates")
    if len(large) <= len(small):
        raise ValueError("large must have more distinct items than small")
    if (large_size is None) != (small_size is None):
        raise ValueError("give both token totals or neither")

    fit = fit_inclusion(large, small, head_fraction)
    if large_size is not None:
        curves = (_curve_known_size(fit.alpha, len(large), large_size),
                  _curve_known_size(fit.alpha, len(small), small_size))
        ratio = large_size / small_size
    else:
        vocabulary = _solve_vocabulary(
            lambda v: _Model(fit.alpha, v).distinct(fit.kappa) - len(small),
            len(large) * 1.001)
        m = _Model(fit.alpha, vocabulary)
        kappa_large = m.kappa_for_distinct(len(large))
        curves = (m.counts(kappa_large, len(large)), m.counts(fit.kappa, len(small)))
        ratio = kappa_large / fit.kappa

    pooled: dict = {}
    for items, curve in zip((large, small), curves):
        for item, count in zip(items, curve):
            pooled[item] = pooled.get(item, 0.0) + float(count)
    order = sorted(pooled, key=pooled.get, reverse=True)
    return MergeResult(order, np.array([pooled[w] for w in order]), fit.alpha, float(ratio))
