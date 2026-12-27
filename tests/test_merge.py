import numpy as np
import pytest
from scipy.stats import kendalltau

from powerlaw_merge import fit_inclusion, merge
from powerlaw_merge.baselines import append
from powerlaw_merge.data import strip_counts, synthetic


def pair(alpha, ratio, seed=0, tokens=1_000_000, vocabulary=50_000):
    rng = np.random.default_rng(seed)
    big = synthetic(alpha, vocabulary, tokens, rng)
    small = synthetic(alpha, vocabulary, tokens // ratio, rng)
    return big, small, strip_counts(big, rng), strip_counts(small, rng)


def tau(order, truth):
    return kendalltau(-np.arange(len(order)), [truth[w] for w in order]).statistic


@pytest.mark.parametrize("alpha", [0.9, 1.0, 1.1, 1.3])
def test_exponent_recovered_without_counts(alpha):
    _, _, a, b = pair(alpha, 30)
    assert fit_inclusion(a, b).alpha == pytest.approx(alpha, rel=0.12)


@pytest.mark.parametrize("ratio", [10, 100])
def test_order_beats_append(ratio):
    big, small, a, b = pair(1.0, ratio)
    truth = big + small
    assert tau(merge(a, b).items, truth) > tau(append(a, b), truth)


def test_size_ratio_within_factor_of_three():
    _, _, a, b = pair(1.0, 30)
    assert 10 < merge(a, b).size_ratio < 90


def test_known_sizes_recover_total_and_counts():
    big, small, a, b = pair(1.0, 10)
    m = merge(a, b, sum(big.values()), sum(small.values()))
    truth = big + small
    true = np.array([truth[w] for w in m.items], float)
    assert m.counts.sum() == pytest.approx(true.sum(), rel=1e-6)
    assert 2 ** np.average(np.abs(np.log2(m.counts / true)), weights=true) < 1.3


def test_output_is_ordered_union():
    _, _, a, b = pair(1.0, 10)
    m = merge(a, b)
    assert set(m.items) == set(a) | set(b) and len(m.items) == len(set(m.items))
    assert (np.diff(m.counts) <= 0).all()
    assert m.frequencies.sum() == pytest.approx(1)


def test_bad_input_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        merge(["a", "a", "b"], ["a"])
    with pytest.raises(ValueError, match="more distinct"):
        merge(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="transition"):
        merge(list(range(1000)), list(range(2000, 2100)))
    _, _, a, b = pair(1.0, 10, tokens=100_000)
    with pytest.raises(ValueError, match="both"):
        merge(a, b, large_size=100_000)
