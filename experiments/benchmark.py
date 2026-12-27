"""Compare the merge with baselines. True counts are used only for scoring."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from powerlaw_merge import merge
from powerlaw_merge.baselines import append, reciprocal_rank
from powerlaw_merge.data import python_reference_tokens, strip_counts, synthetic

SEEDS = 10


def tau(order, truth):
    return kendalltau([-i for i in range(len(order))], [truth[w] for w in order]).statistic


def score(big, small, rng):
    truth = big + small
    a, b = strip_counts(big, rng), strip_counts(small, rng)
    na, nb = sum(big.values()), sum(small.values())
    row = {"tau_append": tau(append(a, b), truth), "tau_rrf": tau(reciprocal_rank(a, b), truth)}
    for label, sizes in (("blind", ()), ("sizes", (na, nb))):
        m = merge(a, b, *sizes)
        true = np.array([truth[w] for w in m.items], float)
        err = np.abs(np.log2(m.counts / true))
        row[f"tau_{label}"] = tau(m.items, truth)
        row[f"fold_{label}"] = 2 ** np.average(err, weights=true)   # token-weighted
        row["alpha_hat"] = m.alpha
        if label == "blind":
            row["ratio_hat"] = m.size_ratio
    return row


def main():
    tokens = np.array(python_reference_tokens())
    cases = []
    for alpha in (0.9, 1.0, 1.1, 1.3):
        for ratio in (10, 30, 100):
            cases.append((f"synthetic a={alpha}", ratio))
    cases += [("python reference", r) for r in (10, 30, 100)]
    rows = []
    for name, ratio in cases:
        runs = []
        for seed in range(SEEDS):
            rng = np.random.default_rng([seed, ratio])
            if name.startswith("synthetic"):
                alpha = float(name.split("=")[1])
                big = synthetic(alpha, 50_000, 1_000_000, rng)
                small = synthetic(alpha, 50_000, 1_000_000 // ratio, rng)
            else:
                t = rng.permutation(tokens)
                cut = len(t) // (ratio + 1)
                small, big = Counter(t[:cut].tolist()), Counter(t[cut:].tolist())
            runs.append(score(big, small, rng))
        rows.append({"data": name, "true_ratio": ratio,
                     **{k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}})
        print(rows[-1], flush=True)
    out = Path(__file__).parents[1] / "results" / "benchmark.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
