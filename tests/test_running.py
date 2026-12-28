import numpy as np
import pytest

from powerlaw_merge.data import strip_counts, synthetic
from powerlaw_merge.metrics import rank_rmse
from powerlaw_merge.running import RunningTotal

V = 5000
P = np.arange(1, V + 1.0) ** -1.0
P /= P.sum()


def stream(skewed, steps=40, seed=0):
    rng = np.random.default_rng(seed)
    big = synthetic(1.0, V, 200_000, rng)
    base = strip_counts(big, rng)
    counts = [big[w] for w in base]
    totals = {t: RunningTotal(base, counts, temper=t) for t in (True, False)}
    q = P * (np.exp(rng.normal(0, 1, V)) if skewed else 1)
    for _ in range(steps):
        draw = rng.multinomial(10_000, q / q.sum())
        b = strip_counts({i: int(c) for i, c in enumerate(draw) if c}, rng)
        for t in totals.values():
            t.add(b)
    return base, totals


def test_clean_batches_keep_their_weight_and_help():
    base, t = stream(False)
    assert t[True].report().weight > 0.7
    assert rank_rmse(t[True].items, P, 300) < rank_rmse(base, P, 300)


def test_shared_skew_is_held_back():
    _, t = stream(True)
    assert t[True].report().weight < 0.2
    assert rank_rmse(t[True].items, P, 300) < 0.6 * rank_rmse(t[False].items, P, 300)


def test_batch_size_estimate():
    _, t = stream(False, steps=1)
    assert t[True].report().size == pytest.approx(0.05, rel=0.25)


def test_new_items_join_and_duplicates_fail():
    base, t = stream(False, steps=1)
    t[True].add(base[:200] + ["brand new"])
    assert "brand new" in t[True].items
    with pytest.raises(ValueError, match="duplicates"):
        t[True].add([1, 1])
