"""Merge Pride and Prejudice with Alice's Adventures in Wonderland, counts removed.

usage: python experiments/books.py PRIDE.txt ALICE.txt

Give the plain-text files from Project Gutenberg (ebooks 1342 and 11). The texts are
not stored in this repository. The merged list is scored against the combined list
made with the true counts.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from powerlaw_merge import merge
from powerlaw_merge.baselines import append, reciprocal_rank
from powerlaw_merge.data import strip_counts
from powerlaw_merge.metrics import rank_errors, rank_rmse, rmse_floor

SEEDS = 20      # each run breaks ties in a different random order
TOPS = (100, 500, None)
RESULTS = Path(__file__).parents[1] / "results"


def words(path):
    """Lower-case words of the book itself, without the Project Gutenberg wrapper."""
    text = Path(path).read_text(encoding="utf-8-sig")
    text = re.split(r"\*\*\* ?START OF TH.*?\*\*\*", text)[1]
    text = re.split(r"\*\*\* ?END OF TH", text)[0]
    text = re.sub(r"(?m)^(Produced by|End of (the )?Project Gutenberg).*$", "", text)
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.replace("\u2019", "'").lower())


def evaluate(big, small, seed):
    rng = np.random.default_rng(seed)
    a, b = strip_counts(big, rng), strip_counts(small, rng)
    truth = big + small
    blind, sized = merge(a, b), merge(a, b, sum(big.values()), sum(small.values()))
    orders = {"append": append(a, b), "rrf": reciprocal_rank(a, b),
              "merge": blind.items, "merge, sizes known": sized.items}
    row = {}
    for name, order in orders.items():
        for top in TOPS:
            row[name, f"rmse_{top or 'all'}"] = rank_rmse(order, truth, top)
        row[name, "tau"] = kendalltau(-np.arange(len(order)), [truth[w] for w in order]).statistic
    for top in TOPS:
        best = sorted(orders["merge"], key=lambda w: -truth[w])
        row["floor", f"rmse_{top or 'all'}"] = rank_rmse(best, truth, top)
    row["merge", "size_ratio"], row["merge", "alpha"] = blind.size_ratio, blind.alpha
    return row, blind.items, sized.items


def main(pride, alice):
    p, l = words(pride), words(alice)
    big, small = Counter(p), Counter(l)
    truth = big + small
    print(f"pride {len(p)} tokens {len(big)} distinct; alice {len(l)} tokens {len(small)} distinct; "
          f"ratio {len(p) / len(l):.2f}; shared {len(big.keys() & small.keys())}; combined {len(truth)}")

    rows = []
    for case in ("books", "control"):
        runs = []
        for seed in range(SEEDS):
            if case == "books":
                pair = big, small
            else:       # same sizes, but both parts drawn from the mixed text
                t = np.random.default_rng(1000 + seed).permutation(p + l)
                pair = Counter(t[len(l):].tolist()), Counter(t[:len(l)].tolist())
            runs.append(evaluate(*pair, seed)[0])
        for key in runs[0]:
            v = [r[key] for r in runs]
            rows.append({"case": case, "method": key[0], "measure": key[1],
                         "mean": f"{np.mean(v):.4g}", "sd": f"{np.std(v, ddof=1):.2g}"})
            print(*rows[-1].values())
    with (RESULTS / "books_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Word-by-word comparison for the first run.
    _, blind, sized = evaluate(big, small, 0)
    err = rank_errors(blind, truth)
    known = {w: i for i, w in enumerate(sized, 1)}
    with (RESULTS / "books_words.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["word", "true_rank", "merged_rank", "merged_rank_sizes_known",
                    "true_count", "count_pride", "count_alice"])
        table = sorted(((i - e, i, word) for i, (word, e) in enumerate(zip(blind, err), 1)))
        for true_rank, i, word in table:
            w.writerow([word, f"{true_rank:g}", i, known[word], truth[word],
                        big[word], small[word]])
    for row in table[:25]:
        print(f"{row[0]:g}", row[1], row[2], known[row[2]], truth[row[2]], big[row[2]], small[row[2]])
    print("largest misses in true top 200:")
    for row in sorted(table[:200], key=lambda r: -abs(r[1] - r[0]))[:12]:
        print(f"{row[0]:g}", row[1], row[2], "pride", big[row[2]], "alice", small[row[2]])


if __name__ == "__main__":
    main(*sys.argv[1:3])
