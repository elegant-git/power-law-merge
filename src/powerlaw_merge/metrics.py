"""How far a merged order is from the order of the full population."""
import numpy as np
from scipy.stats import rankdata


def rank_errors(order, population):
    """Rank error per item. `population` maps items to true counts or probabilities.

    True ranks run over the items in `order`; tied items share their average rank.
    """
    values = np.array([population[w] for w in order], float)
    return np.arange(1, len(order) + 1) - rankdata(-values, method="average")


def rank_rmse(order, population, top=None):
    """Root mean square rank error, optionally for the `top` true items only."""
    err = rank_errors(order, population)
    if top is not None:
        true = np.arange(1, len(order) + 1) - err
        err = err[true <= top]
    return float(np.sqrt(np.mean(err ** 2)))


def rmse_floor(order, population):
    """Smallest RMSE of any strict order: what ties in the population cost."""
    return rank_rmse(sorted(order, key=lambda w: -population[w]), population)
