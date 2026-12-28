"""Many small merges into one running total, scored by RMS rank error.

same      every batch is a clean sample of the population
topical   every batch has its own skew
one-topic every batch shares one skew, so the errors never average out

Methods: base only (never merge), re-merge (call merge() again each time), add (plain
addition), per batch (tempered, each batch its own source), pooled (tempered, default).
"""
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from powerlaw_merge import merge
from powerlaw_merge.data import strip_counts, synthetic
from powerlaw_merge.metrics import rank_rmse
from powerlaw_merge.running import RunningTotal

V, BASE, BATCH, STEPS, SEEDS = 20_000, 500_000, 10_000, 100, 5
MARKS = (10, 50, 100)      # combined batch tokens: 0.2x, 1x and 2x the starting list


def run(kind, alpha, seed):
    rng = np.random.default_rng([seed, int(alpha * 10)])
    p = np.arange(1, V + 1.0) ** -alpha
    p /= p.sum()
    skew = lambda: np.exp(rng.normal(0, 1, V))
    fixed = skew()
    base = strip_counts(synthetic(alpha, V, BASE, rng), rng)

    def batch():
        q = p * {"same": lambda: 1, "topical": skew, "one-topic": lambda: fixed}[kind]()
        draw = rng.multinomial(BATCH, q / q.sum())
        return strip_counts({i: int(c) for i, c in enumerate(draw) if c}, rng)

    first = batch()
    start = merge(base, first)      # sets the starting weights; `first` is then the first batch
    pos = {w: i for i, w in enumerate(base)}
    weights0 = dict(zip(start.items, start.weights))
    # starting weights by base rank, so the starting order is exactly the base order
    curve = np.sort([weights0[w] for w in base])[::-1]
    runs = {"re-merge": None, "add": RunningTotal(base, curve, temper=False),
            "per batch": RunningTotal(base, curve), "pooled": RunningTotal(base, curve)}
    remerged, seen, out = base, list(base), {}
    for step in range(1, STEPS + 1):
        b = first if step == 1 else batch()
        seen += [w for w in b if w not in pos and not pos.update({w: 0})]
        remerged = merge(remerged, b).items
        for k, r in runs.items():
            if r is not None:
                r.add(b, source=step if k == "per batch" else "batches")
        if step in MARKS:
            orders = {"base only": seen, "re-merge": remerged,
                      **{k: r.items for k, r in runs.items() if r is not None}}
            for k, o in orders.items():
                out[k, step] = (rank_rmse(o, p), rank_rmse(o, p, 500))
    return out, runs["pooled"].report().weight


def main():
    rows = []
    pool = Pool()
    for alpha in (1.0, 1.2):
        for kind in ("same", "topical", "one-topic"):
            res = pool.starmap(run, [(kind, alpha, s) for s in range(SEEDS)])
            for step in MARKS:
                for k in ("base only", "re-merge", "add", "per batch", "pooled"):
                    full, top = np.mean([r[0][k, step] for r in res], axis=0)
                    rows.append({"alpha": alpha, "stream": kind, "merges": step, "method": k,
                                 "rmse": round(full, 1), "rmse_top500": round(top, 2),
                                 "final_pooled_weight": round(np.mean([r[1] for r in res]), 3)})
                print(alpha, kind, step, *(f"{r['method']}: {r['rmse']}/{r['rmse_top500']}" for r in rows[-5:]),
                      "w", rows[-1]["final_pooled_weight"], flush=True)
    path = Path(__file__).parents[1] / "results" / "stream.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
