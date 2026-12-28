import pytest
from powerlaw_merge.metrics import rank_rmse, rmse_floor


def test_rank_rmse():
    pop = {"a": 9, "b": 5, "c": 2}
    assert rank_rmse(["a", "b", "c"], pop) == 0
    assert rank_rmse(["b", "a", "c"], pop) == pytest.approx((2 / 3) ** 0.5)
    assert rank_rmse(["a", "c", "b"], pop, top=1) == 0


def test_floor_is_cost_of_ties():
    pop = {"a": 9, "b": 1, "c": 1}
    assert rmse_floor(["c", "a", "b"], pop) == pytest.approx((0.5 / 3) ** 0.5)
