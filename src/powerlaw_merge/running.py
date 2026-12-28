"""A running total that many small, count-free lists can join without skewing it.

Gamma-Poisson model with the starting list as the prior. An item's rate is its count
in the starting list, which has exposure 1. Batches are pooled by source. If a source
has combined size S and its items vary from the population by a relative variance rho,
its evidence about an item with rate r is S / (1 + rho * S * r). That approaches a
ceiling of 1 / (rho * r) as S grows, so repetition cannot outvote the prior.

rho is measured from the source's combined disagreement with the starting list. Skews
that differ between batches average out and rho falls. A shared skew stays, and so
does its rho.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc


@dataclass(frozen=True)
class SourceReport:
    size: float         # combined size of the source relative to the starting list
    dispersion: float   # rho: 0 for clean samples, larger for a persistent skew
    weight: float       # evidence used / evidence offered, averaged over tokens


class RunningTotal:
    def __init__(self, items, counts, temper: bool = True):
        """`temper=False` gives plain addition, with no protection against skew."""
        self._items = list(items)
        self.index = {w: i for i, w in enumerate(self._items)}
        if len(self.index) != len(self._items) or len(self._items) != len(counts):
            raise ValueError("items must be distinct and match counts")
        self.prior = np.asarray(counts, float).copy()
        self.n_start = len(self._items)
        self.temper = temper
        self.sources: dict = {}     # name -> [size, counts]

    def _relative_size(self, present: np.ndarray) -> float:
        """Batch size from which starting items it contains.

        Rarely seen items are skipped: having been seen at all, their rates are
        biased upwards.
        """
        prior = self.prior[:self.n_start]
        use = prior >= min(5.0, np.quantile(prior, 0.9))
        rate, hits = prior[use], present[:self.n_start][use].sum()
        if hits == 0 or hits == len(rate):
            raise ValueError("cannot size this batch: no overlap, or every common item present")
        f = lambda ls: -np.expm1(-np.exp(ls) * rate).sum() - hits
        return float(np.exp(brentq(f, -60, 20)))

    def _batch_counts(self, size: float, length: int, exact_below: int = 30) -> np.ndarray:
        """Expected count at each batch rank, read off the starting list itself."""
        mu = np.sort(size * self.prior)[::-1]
        value, times = np.unique(mu, return_counts=True)    # rare items share few values
        at_least = np.array([times @ gammainc(n, value) for n in range(1, exact_below + 1)])
        k = np.arange(1, length + 1)
        low = np.searchsorted(-at_least, -(k - 0.5), side="right")
        head = np.where(k <= len(mu), mu[np.minimum(k, len(mu)) - 1], 0)
        return np.maximum(1.0, np.where(low >= exact_below, np.maximum(head, exact_below), low))

    def add(self, batch, source="batches") -> SourceReport:
        """Add a ranked list, most frequent first, with no counts.

        Batches share one source unless told otherwise, which is the safe choice.
        Name separate sources only when their skews are known to be independent.
        """
        batch = list(batch)
        if len(set(batch)) != len(batch):
            raise ValueError("batch contains duplicates")
        present = np.zeros(len(self._items), bool)
        present[[self.index[w] for w in batch if w in self.index]] = True
        size = self._relative_size(present)
        counts = self._batch_counts(size, len(batch))

        new = [w for w in batch if w not in self.index]
        for w in new:
            self.index[w] = len(self._items)
            self._items.append(w)
        self.prior = np.append(self.prior, np.zeros(len(new)))
        for entry in self.sources.values():
            entry[1] = np.append(entry[1], np.zeros(len(new)))
        entry = self.sources.setdefault(source, [0.0, np.zeros(len(self._items))])
        entry[0] += size
        entry[1][[self.index[w] for w in batch]] += counts
        return self.report(source)

    def _dispersion(self, size: float, x: np.ndarray) -> float:
        """Relative variance left after sampling noise in the source and the prior."""
        mu = size * self.prior
        use = (mu >= 5) & (self.prior >= 5)
        if not self.temper or use.sum() < 10:
            return 0.0
        mu, d = mu[use], (x - mu)[use]
        return max(0.0, float(np.mean((d ** 2 - mu * (1 + size)) / mu ** 2)))

    def _weights(self, name):
        size, x = self.sources[name]
        rho = self._dispersion(size, x)
        rate = (self.prior + x) / (1 + size)
        return rho, 1 / (1 + rho * size * rate)

    def report(self, source="batches") -> SourceReport:
        size, _ = self.sources[source]
        rho, w = self._weights(source)
        return SourceReport(size, rho, float(np.average(w, weights=self.prior)))

    @property
    def rates(self) -> np.ndarray:
        """Posterior mean rate of each item, in starting-list counts."""
        top, exposure = self.prior.copy(), np.ones(len(self.prior))
        for name, (size, x) in self.sources.items():
            _, w = self._weights(name)
            top += w * x
            exposure += w * size
        return top / exposure

    @property
    def items(self) -> list:
        return [self._items[i] for i in np.argsort(-self.rates, kind="stable")]
