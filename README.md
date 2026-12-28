# power-law-merge

**Goal:** recover the order of the combined data without ever seeing the counts.

Take two lists ranked by frequency, such as the words of a large and a small text, with
the counts removed. The output is one merged order, as close as possible to the order
the combined counts would give. It is meant for data that roughly follows a
[power law](https://en.wikipedia.org/wiki/Power_law), where one sample is at least ten
times the size of the other.

**Status:** working baseline. Over the full list, a single merge has beaten keeping
the large list's order in every test so far. On the top 500 there are exceptions, shown
below. Repeated small merges are protected against skew.

## Background

- [Power law](https://en.wikipedia.org/wiki/Power_law): one quantity varies as a fixed
  power of another. Here, frequency falls as a power of rank.
- [Zipf's law](https://en.wikipedia.org/wiki/Zipf%27s_law): the case best known from word
  frequencies, where frequency is roughly proportional to 1 / rank.
- [Zipf-Mandelbrot law](https://en.wikipedia.org/wiki/Zipf%E2%80%93Mandelbrot_law): adds
  a shift to the rank, which bends the curve for the most common items. It is a
  candidate for the next version of the model.

## Use

```bash
pip install -e ".[dev]"
pytest
python experiments/benchmark.py     # rewrites results/benchmark.csv, about 30 s
```

```python
from powerlaw_merge import merge

m = merge(large_words, small_words)                    # most frequent first, no counts
m = merge(large_words, small_words, 1_000_000, 50_000) # token totals known
m.items     # the merged order
```

## How it works

The order alone does not show the scale, but overlap and list length do. How quickly
the large list's items stop appearing in the small list gives the exponent and the small
sample's scale. The list lengths then give the vocabulary and the size ratio.
These put both lists on one scale, so they can be sorted together.
Details are in [docs/method.md](docs/method.md).

## Main metric: RMS rank error

The target is the order of the full population, meaning both samples pooled. The score
is the root mean square difference between an item's merged rank and its true rank.
Tied items share their average true rank, so no strict order can reach zero; *floor* is
the best possible score. *Excess removed* is how much of append's error above the floor
the merge removes. Means of 20 runs, no counts or sizes given. Reproduce with
`python experiments/order_rmse.py` (about a minute).

| Data | Ratio | Append | RRF | Merge | Floor | Excess removed | Append, top 500 | Merge, top 500 |
|---|---|---|---|---|---|---|---|---|
| synthetic 0.9 | 10 | 2682 | 7244 | 1794 | 1024 | 54% | 6.5 | 6.0 |
| synthetic 0.9 | 30 | 1818 | 6659 | 1419 | 1072 | 53% | 4.1 | 4.2 |
| synthetic 0.9 | 100 | 1363 | 4760 | 1257 | 1091 | 39% | 2.4 | 2.8 |
| synthetic 1.0 | 10 | 2996 | 6581 | 1871 | 1387 | 70% | 6.0 | 3.9 |
| synthetic 1.0 | 30 | 2144 | 5671 | 1691 | 1453 | 66% | 3.8 | 2.9 |
| synthetic 1.0 | 100 | 1721 | 3980 | 1549 | 1476 | 70% | 2.2 | 1.9 |
| synthetic 1.1 | 10 | 3444 | 5746 | 2152 | 1980 | 88% | 5.8 | 3.1 |
| synthetic 1.1 | 30 | 2644 | 4771 | 2138 | 2054 | 86% | 3.7 | 2.1 |
| synthetic 1.1 | 100 | 2276 | 3498 | 2106 | 2078 | 86% | 2.2 | 1.5 |
| synthetic 1.3 | 10 | 3211 | 3805 | 2541 | 2502 | 95% | 6.6 | 2.5 |
| synthetic 1.3 | 30 | 2734 | 3270 | 2490 | 2477 | 95% | 4.0 | 1.9 |
| synthetic 1.3 | 100 | 2549 | 2813 | 2469 | 2465 | 95% | 2.5 | 1.4 |
| python reference | 10 | 212 | 367 | 183 | 135 | 38% | 14.8 | 8.8 |
| python reference | 30 | 167 | 335 | 158 | 135 | 29% | 8.8 | 5.8 |
| python reference | 100 | 146 | 258 | 142 | 135 | 29% | 5.4 | 3.9 |

The merge beats append in every run on the full list. On the top 500 it wins on average
in all rows except synthetic 0.9 at ratios 30 and 100.

On the real text, giving the small list twice its estimated weight lowers the error
further (`w=2` in `results/order_rmse.csv`), but the same change hurts on synthetic data.
The weight is the useful part of the size estimate, so it needs a rule that uses no counts.

## Many small merges into a running total

```python
from powerlaw_merge.running import RunningTotal

first = merge(large_words, small_words)
total = RunningTotal(first.items, first.weights)
total.add(next_small_list)      # repeat for every small list
total.items, total.report()     # report().weight near 0 means the batches look skewed
```

The starting list is a gamma-Poisson prior. All batches are pooled and compared with it.
Their evidence about an item with rate r is S / (1 + rho S r), where S is their combined
size and rho is their measured disagreement beyond sampling noise. Clean batches give
rho near 0 and count in full. A skew that persists keeps rho large, and the evidence
then has a ceiling however many batches arrive.

RMS rank error on the top 500 items, with the full list in brackets, after 100 merges
that together hold twice the tokens of the starting list. Synthetic data, means of 5
runs. Reproduce with `python experiments/stream.py` (about 3 minutes).

| Exponent | Stream | Never merge | Re-merge each time | Plain addition | Tempered, pooled |
|---|---|---|---|---|---|
| 1.0 | same | 27.2 (3436) | 23.0 (2919) | 15.8 (2489) | 15.8 (2489) |
| 1.0 | topical | 27.2 (3436) | 32.7 (2868) | 25.0 (2596) | 25.0 (2596) |
| 1.0 | one-topic | 27.2 (3429) | 231.0 (3602) | 195.1 (3849) | 27.1 (3316) |
| 1.2 | same | 28.1 (4011) | 18.7 (3240) | 16.3 (3004) | 16.3 (3004) |
| 1.2 | topical | 28.1 (4021) | 23.9 (3515) | 22.7 (3326) | 25.0 (3354) |
| 1.2 | one-topic | 28.1 (3885) | 99.2 (3627) | 161.2 (3772) | 27.8 (3675) |

*Same*: clean samples. *Topical*: each batch has its own skew. *One-topic*: all batches
share one skew.

Limits: the starting list is trusted, so a real change in the population is held back
just like a skew. When skews are independent, tempering can cost a little (topical,
exponent 1.2). This has not been tested on real text yet.

## Drift at ratios of 10,000 and 100,000

Drift is the RMS change in position of the starting list's top items. It depends almost
entirely on S, the combined size of all small lists relative to the starting list. For
the top T items, a skew with relative spread d gives about d T S / (sqrt(3) alpha) ranks
when S is small, and less than that as S nears 1. In the simulation (alpha 1.2,
100,000,000 tokens, d = 1.3, plain addition with exact counts), the top 500 moved 2.9
ranks at S = 0.01, 20 at 0.1 and 102 at 1. The formula gives 3.2, 32 and 315.
See `experiments/extreme_ratio.py` and `results/extreme_ratio.csv`.

## Test on two books: Pride and Prejudice and Alice in Wonderland

Each book's words were counted and ranked, the counts were dropped, and the two lists
were merged. The result was scored against the combined list made with the true counts.

| | Pride and Prejudice | Alice's Adventures in Wonderland | Combined |
|---|---|---|---|
| Words | 122,141 | 26,693 | 148,834 |
| Distinct words | 6,346 | 2,632 | 7,396 |

RMS rank error against the true combined list, lower is better. Means of 20 random tie
orders.

| Method | Top 100 | Top 500 | All words | Kendall's tau |
|---|---|---|---|---|
| Append | 629.0 | 919.6 | 1209 | 0.735 |
| RRF | 26.1 | 104.9 | 1111 | 0.737 |
| **Merge, lists only** | 11.0 | 156.8 | 931 | 0.803 |
| **Merge, sizes known** | 7.5 | 73.6 | 802 | 0.830 |
| Best possible | 0.2 | 1.8 | 516 |  |

Control: the same sizes, but both parts drawn at random from the two books mixed
together, so the only difference between the lists is size and chance.

| Method | Top 100 | Top 500 | All words | Kendall's tau |
|---|---|---|---|---|
| Append | 1.9 | 17.9 | 799 | 0.829 |
| RRF | 2.9 | 33.8 | 870 | 0.801 |
| **Merge, lists only** | 1.2 | 5.7 | 610 | 0.881 |
| **Merge, sizes known** | 1.1 | 7.6 | 688 | 0.852 |
| Best possible | 0.2 | 1.8 | 516 |  |

Selected words from one run (all of them are in `results/books_words.csv`):

| Word | True rank | Merged rank | Merged rank, sizes known |
|---|---|---|---|
| the | 1 | 1 | 1 |
| to | 2 | 2 | 2 |
| and | 3 | 3 | 3 |
| of | 4 | 4 | 4 |
| a | 5 | 6 | 5 |
| i | 6 | 7 | 7 |
| her | 7 | 5 | 6 |
| she | 8 | 8 | 8 |
| in | 9 | 9 | 9 |
| was | 10 | 10 | 10 |
| alice | 58 | 153 | 104 |
| off | 145 | 188 | 144 |
| catherine | 173 | 230 | 217 |

### Notes

- **Order holds up for common words.** The merged top ten has the same ten words as
  the true top ten, each within two places. Over all words, the merge removes 40% of
  append's excess error above the best possible score, or 59% with sizes known. The
  control removes 67%.
- **RRF beats the lists-only merge on the top 500** (105 against 157). With sizes known
  the merge wins (74).
- **Why the control does better:** the method reads the exponent from which words of the large list appear in
  the small one. In the books, words are missing because the books differ, not only because Alice
  is short. That flattens the curve: the fitted exponent is 0.61, against 1.33 in the
  control. The estimated size ratio, 3.8 against a true 4.6, is close, but it comes
  from the same bad fit and should not be trusted.
- **Names are the largest misses.** "alice" is true rank 58 but merged rank 153, because it
  appears in one book only.
- **This is outside the intended range.** The method assumes one source and a size ratio
  of at least 10. This test breaks both, so it is a stress test.
- `RunningTotal` was not used. It is built to resist a small text that differs, and here
  the target is the plain sum of both.

### References and reproduction

- Jane Austen, *Pride and Prejudice*. Project Gutenberg ebook 1342,
  <https://www.gutenberg.org/ebooks/1342>
- Lewis Carroll, *Alice's Adventures in Wonderland*. Project Gutenberg ebook 11,
  <https://www.gutenberg.org/ebooks/11>
- Copies used: GITenberg mirrors of the same ebooks, because gutenberg.org was not
  reachable from the test machine. Current Gutenberg files may be newer editions, so
  counts can differ slightly.
  - [Pride-and-Prejudice_1342](https://github.com/GITenberg/Pride-and-Prejudice_1342),
    file `1342-0.txt` (updated March 10, 2018), commit `81db45c`, SHA-256 `48e05228...`
  - [Alice-s-Adventures-in-Wonderland_11](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11),
    file `11-0.txt` (updated October 6, 2016), commit `7f18748`, SHA-256 `49a0b272...`

Words are lower-cased runs of letters, with apostrophes kept inside a word. The Project
Gutenberg header and license are removed first. The texts are not stored here.

```bash
python experiments/books.py 1342-0.txt 11-0.txt     # a few seconds
```

## Secondary results: Kendall's tau

Means of 10 runs. *Order* is Kendall's tau-b against the true pooled counts (higher is
better). *Append* keeps the large list's order and adds
new items at the end. *RRF* is reciprocal rank fusion. Ties are shuffled before the
counts are removed, so the order leaks nothing.

| Data | True ratio | Estimated ratio | Alpha | Order: append | Order: RRF | Order: merge | Order: merge, sizes known |
|---|---|---|---|---|---|---|---|
| synthetic a=0.9 | 10 | 4.8 | 0.93 | 0.915 | 0.751 | 0.948 | 0.957 |
| synthetic a=0.9 | 30 | 15.9 | 0.91 | 0.946 | 0.812 | 0.959 | 0.962 |
| synthetic a=0.9 | 100 | 45.3 | 0.92 | 0.960 | 0.896 | 0.963 | 0.965 |
| synthetic a=1.0 | 10 | 6.0 | 1.03 | 0.903 | 0.777 | 0.944 | 0.937 |
| synthetic a=1.0 | 30 | 16.9 | 1.04 | 0.933 | 0.838 | 0.947 | 0.944 |
| synthetic a=1.0 | 100 | 56.0 | 1.03 | 0.947 | 0.903 | 0.951 | 0.951 |
| synthetic a=1.1 | 10 | 6.6 | 1.15 | 0.877 | 0.787 | 0.925 | 0.903 |
| synthetic a=1.1 | 30 | 20.7 | 1.13 | 0.908 | 0.842 | 0.925 | 0.918 |
| synthetic a=1.1 | 100 | 69.8 | 1.13 | 0.920 | 0.891 | 0.925 | 0.924 |
| synthetic a=1.3 | 10 | 7.8 | 1.36 | 0.802 | 0.752 | 0.850 | 0.833 |
| synthetic a=1.3 | 30 | 23.8 | 1.35 | 0.832 | 0.792 | 0.849 | 0.846 |
| synthetic a=1.3 | 100 | 79.2 | 1.32 | 0.844 | 0.826 | 0.850 | 0.849 |
| python reference | 10 | 25.3 | 1.37 | 0.908 | 0.822 | 0.923 | 0.905 |
| python reference | 30 | 68.9 | 1.21 | 0.931 | 0.855 | 0.936 | 0.937 |
| python reference | 100 | 139.5 | 1.02 | 0.941 | 0.899 | 0.943 | 0.944 |

Synthetic data has 1,000,000 tokens in the large sample and a 50,000-item vocabulary.
The real text is the Python language reference that ships with Python (about 75,000
words). Its words are split at random, so both parts follow the same distribution.

- Without sizes, the merge orders items better than append in every row.
- Knowing the sizes does not reliably help the order. On real text at ratio 10 it is
  slightly worse than append.
- The estimated size ratio is too low on synthetic data and too high on real text.

## Research notes

### What the experiments showed

1. **Order alone hides the scale; overlap reveals it.** Rescaling a power law only
   multiplies it by a constant. The exponent and scale come from which large-list items
   appear in the small list, and from the list lengths.
2. **The vocabulary has to be finite.** The first version assumed each list ended at a
   count of one. Its size ratio was 2 to 6 times too low, and it often ordered items
   worse than append. Modelling the vocabulary fixed the ordering.
3. **Head slope cannot be read from overlap.** Common items appear in both lists, so
   their presence says almost nothing about the slope there.
4. **Rank error has a floor.** Tied items have no true order. Judge methods by their
   error above the floor, not by the raw number.
5. **Size matters mainly as a weight.** On the real text, doubling the small list's
   weight removed 62 to 67% of the excess error instead of 29 to 38%. It made synthetic
   data worse, so a fixed setting will not do.
6. **Skew must be judged in total.** Tempering each batch separately still drifted,
   because each small skew looks harmless alone. Pooling all batches before comparing
   them with the starting list stopped it.
7. **Do not chain `merge()` calls.** Each call forgets how much evidence came before.
   Use `RunningTotal`.
8. **At 10,000 to 100,000 times, combined size is what counts.** One merge moves
   nothing in the top 500. Drift passes the starting list's own sampling error near a
   combined size of 1%, if every batch shares one skew.

### Does network data follow a power law?

Read from search extracts, not full papers. Check the originals before citing.

| Data | Evidence | Source |
|---|---|---|
| DNS lookups by name | Good: name popularity is Zipf-like | [Jung et al. 2002](https://www.cs.princeton.edu/courses/archive/fall06/cos561/papers/jung02.pdf), via [this summary](https://mosharaf.com/blog/2009/11/05/dns-performance-and-the-effectiveness-of-caching/) |
| Packets by source or destination | Good, but as a two-parameter Zipf-Mandelbrot curve, not a single exponent | [Kepner et al. 2019](https://arxiv.org/abs/1904.04396), [2022](https://arxiv.org/abs/2201.06096) |
| Traffic volume over time | Mostly no: log-normal fits better | [18-year traffic study](https://arxiv.org/abs/2007.10150) |
| Routing and topology | Disputed: traceroute sampling can create an apparent power law | [Clauset and Moore 2004](https://arxiv.org/abs/cond-mat/0410059), [Broido and Clauset 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6399239) |
| Firewall rule hits | Skewed, but no rigorous power-law test found. Rule order also affects the counts | [Mohan et al.](https://core.ac.uk/download/225892768.pdf) |

DNS query logs look like the best next dataset. The Zipf-Mandelbrot result supports
replacing the single exponent, which is also what the real text needs.

### Not tested yet

- Running totals on real text or network data; those results are synthetic only.
- Tempered merging beyond 100 batches.
- Real change in the population, which the method resists just as it resists skew.
- The author's earlier scaling result, which is not in this repository yet.

## Next steps

1. Find a count-free rule for the small list's weight, scored by RMS rank error.
2. Write up the existing scaling result in [docs/prior_result.md](docs/prior_result.md)
   and check it against step 1 of the method.
3. Replace the single exponent with a two-slope or
   [Zipf-Mandelbrot](https://en.wikipedia.org/wiki/Zipf%E2%80%93Mandelbrot_law) curve for real text.
4. Correct the bias in alpha caused by noise in the large list's ranks.
5. Make the exponent fit robust to texts that differ in vocabulary, which distorted
   it in the two-book test.
6. Test on a full textbook split by chapter, where the two parts differ in topic.
7. Add confidence intervals for alpha and the size ratio.
8. Test on DNS query logs, with names anonymised.
