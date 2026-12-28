"""Drift when the starting list is 10^4 to 10^5 times larger than each small list.

Drift: RMS change in position of the starting list's top items after merging.
Error: RMS rank error of the true top items against the true population.
S is the combined size of the small lists relative to the starting list.
"""
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from powerlaw_merge import merge
from powerlaw_merge.data import strip_counts
from powerlaw_merge.running import RunningTotal

ALPHA, V, BASE, SEEDS = 1.2, 1_000_000, 100_000_000, 4
MARKS, TOPS = (1, 10, 100), (500, 10_000)


def positions(order):
    pos = np.full(V, V)
    pos[np.asarray(order)] = np.arange(len(order))
    return pos


def measure(pos, start):
    out = []
    for top in TOPS:
        ids = np.flatnonzero(start < top)
        out += [np.sqrt(np.mean((pos[ids] - start[ids]) ** 2.0)),
                np.sqrt(np.mean((pos[:top] - np.arange(top)) ** 2.0))]
    return out


def run(ratio, kind, seed):
    rng = np.random.default_rng([seed, ratio])
    p = np.arange(1, V + 1.0) ** -ALPHA
    p /= p.sum()
    q = p * (np.exp(rng.normal(0, 1, V)) if kind == "skewed" else 1)
    q /= q.sum()
    n = BASE // ratio
    counts = rng.multinomial(BASE, p)
    seen = np.flatnonzero(counts)
    base = seen[np.lexsort((rng.random(len(seen)), -counts[seen]))].tolist()
    start = positions(base)

    def batch():
        d = rng.multinomial(n, q)
        ids = np.flatnonzero(d)
        return strip_counts(dict(zip(ids.tolist(), d[ids].tolist())), rng)

    rows = [(ratio, kind, 0, "start", *measure(start, start), 0)]
    first = batch()
    m = merge(base, first)
    rows.append((ratio, kind, 1, "merge()", *measure(positions(m.items), start), 1 / m.size_ratio))
    known = dict(zip(m.items, m.weights))
    total = RunningTotal(base, np.sort([known[w] for w in base])[::-1])
    for step in range(1, MARKS[-1] + 1):
        rep = total.add(first if step == 1 else batch())
        if step in MARKS:
            for temper in (False, True):
                total.temper = temper
                rows.append((ratio, kind, step, "pooled" if temper else "add",
                             *measure(positions(total.items), start), rep.size))
            total.temper = True
    # Longer streams with exact counts, drawn in one go: plain addition only.
    for steps in (100, 1000, 10_000):
        c = counts + rng.multinomial(n * steps, q)
        o = np.lexsort((start, -c))
        rows.append((ratio, kind, steps, "add, exact counts", *measure(positions(o), start), steps / ratio))
    return rows


def main():
    jobs = [(r, k, s) for r in (10_000, 100_000) for k in ("same", "skewed") for s in range(SEEDS)]
    with Pool(2) as pool:
        res = pool.starmap(run, jobs, chunksize=1)
    names = ["ratio", "stream", "merges", "method", "drift_500", "error_500", "drift_10k", "error_10k", "size_estimate"]
    out = []
    for i in range(0, len(jobs), SEEDS):
        for same in zip(*res[i:i + SEEDS]):
            out.append([*same[0][:4], *(float(f"{v:.4g}") for v in np.mean([r[4:] for r in same], axis=0))])
            print(*out[-1], flush=True)
    path = Path(__file__).parents[1] / "results" / "extreme_ratio.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerows(out)


if __name__ == "__main__":
    main()
