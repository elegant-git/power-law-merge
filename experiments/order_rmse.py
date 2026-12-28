"""RMS rank error against the full population (the two samples pooled)."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from powerlaw_merge import merge
from powerlaw_merge.baselines import append, reciprocal_rank
from powerlaw_merge.core import _Model, _solve_vocabulary, fit_inclusion
from powerlaw_merge.data import python_reference_tokens, strip_counts, synthetic
from powerlaw_merge.metrics import rank_rmse, rmse_floor

SEEDS = 20
WEIGHTS = (0.25, 0.5, 2, 4)


def weighted(a, b):
    """Merges in which the small list's counts are scaled by a weight."""
    fit = fit_inclusion(a, b)
    v = _solve_vocabulary(lambda v: _Model(fit.alpha, v).distinct(fit.kappa) - len(b), len(a) * 1.001)
    m = _Model(fit.alpha, v)
    ca = dict(zip(a, m.counts(m.kappa_for_distinct(len(a)), len(a))))
    cb = dict(zip(b, m.counts(fit.kappa, len(b))))
    items = a + [w for w in b if w not in ca]
    return {f"w={w}": sorted(items, key=lambda i: -(ca.get(i, 0) + w * cb.get(i, 0))) for w in WEIGHTS}


def main():
    text = np.array(python_reference_tokens())
    out = []
    for name in ("synthetic 0.9", "synthetic 1.0", "synthetic 1.1", "synthetic 1.3", "python reference"):
        for ratio in (10, 30, 100):
            runs = []
            for seed in range(SEEDS):
                rng = np.random.default_rng([seed, ratio])
                if name.startswith("synthetic"):
                    al = float(name.split()[1])
                    big, small = (synthetic(al, 50_000, n, rng) for n in (1_000_000, 1_000_000 // ratio))
                else:
                    t = rng.permutation(text)
                    cut = len(t) // (ratio + 1)
                    small, big = Counter(t[:cut].tolist()), Counter(t[cut:].tolist())
                a, b = strip_counts(big, rng), strip_counts(small, rng)
                pop = big + small
                orders = {"append": append(a, b), "rrf": reciprocal_rank(a, b),
                          "merge": merge(a, b).items, **weighted(a, b)}
                row = {k: rank_rmse(o, pop) for k, o in orders.items()}
                row["floor"] = rmse_floor(orders["merge"], pop)
                for k in ("append", "merge"):
                    row[f"{k}_top500"] = rank_rmse(orders[k], pop, 500)
                row["wins"] = row["merge"] < row["append"]
                row["wins_top500"] = row["merge_top500"] < row["append_top500"]
                row["items"] = len(pop)
                runs.append(row)
            out.append({"data": name, "ratio": ratio,
                        **{k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]}})
            print(out[-1], flush=True)
    path = Path(__file__).parents[1] / "results" / "order_rmse.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, out[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
