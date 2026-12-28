# power-law-merge

**Goal:** recover the order of the combined data without ever seeing the counts.

Take two lists ranked by frequency, such as the words of a large and a small text, with
the counts removed. The output is one merged order, as close as possible to the order
the combined counts would give. It is meant for data that roughly follows a
[power law](https://en.wikipedia.org/wiki/Power_law), where one sample is at least ten
times the size of the other.

**Status:** a working first version. Counting every word, a single merge has beaten simply
keeping the large list's order in every test so far. Among the 500 most common words
there are a few exceptions, listed below. In simulations, many small merges in
a row can be added without dragging the result off course.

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

A ranked list says which word is more common, but not by how much. To merge two lists,
you need to know how much a place in one is worth compared with a place in the other.

1. Go down the large list and check which of its words also appear in the small one. Common
   words nearly always do, and rare words often do not. How quickly they stop appearing
   shows how steeply word use falls off (the *exponent*) and how small the small list is.
2. The lengths of the two lists then show how much bigger the large one is.
3. With both lists on the same scale, add up what each word is worth in each list, and
   sort.

The formulas are in [docs/method.md](docs/method.md).

## How the results are scored

Each score says **roughly how many places a word lands from where it belongs**. The right
place comes from adding up the real counts, which the merge never sees. Zero is perfect,
and lower is better.

The score is a root mean square (RMS), so one word that is far off hurts much more than
many words that are slightly off. The [two-book test](#two-examples-of-one-word-hurting-the-score)
shows how much a single word can matter.

The merge is compared with two simple methods:

- **Keep the large list's order:** ignore the small list, except to add its new words at
  the end.
- **Rank fusion:** reciprocal rank fusion, a standard way to combine rankings. It treats
  both lists as equally important, whatever their size.

**Best possible** is the score a perfect method would get. It is not zero, because many
rare words have the same count. Tied words have no true order, so any order gets some of
them "wrong". What matters is how far a method is above this number. **Avoidable error
removed** says how much of that gap the merge closes, compared with keeping the large
list's order.

## Results when both lists come from the same source

The merge sees only the two lists: no counts and no sizes. Each row is the average of 20
runs.

| Data | Size ratio | Keep large list's order | Rank fusion | Merge | Best possible | Avoidable error removed | Top 500: keep large list's order | Top 500: merge |
|---|---|---|---|---|---|---|---|---|
| simulated, exponent 0.9 | 10 | 2682 | 7244 | 1794 | 1024 | 54% | 6.5 | 6.0 |
| simulated, exponent 0.9 | 30 | 1818 | 6659 | 1419 | 1072 | 53% | 4.1 | 4.2 |
| simulated, exponent 0.9 | 100 | 1363 | 4760 | 1257 | 1091 | 39% | 2.4 | 2.8 |
| simulated, exponent 1.0 | 10 | 2996 | 6581 | 1871 | 1387 | 70% | 6.0 | 3.9 |
| simulated, exponent 1.0 | 30 | 2144 | 5671 | 1691 | 1453 | 66% | 3.8 | 2.9 |
| simulated, exponent 1.0 | 100 | 1721 | 3980 | 1549 | 1476 | 70% | 2.2 | 1.9 |
| simulated, exponent 1.1 | 10 | 3444 | 5746 | 2152 | 1980 | 88% | 5.8 | 3.1 |
| simulated, exponent 1.1 | 30 | 2644 | 4771 | 2138 | 2054 | 86% | 3.7 | 2.1 |
| simulated, exponent 1.1 | 100 | 2276 | 3498 | 2106 | 2078 | 86% | 2.2 | 1.5 |
| simulated, exponent 1.3 | 10 | 3211 | 3805 | 2541 | 2502 | 95% | 6.6 | 2.5 |
| simulated, exponent 1.3 | 30 | 2734 | 3270 | 2490 | 2477 | 95% | 4.0 | 1.9 |
| simulated, exponent 1.3 | 100 | 2549 | 2813 | 2469 | 2465 | 95% | 2.5 | 1.4 |
| Python manual (real text) | 10 | 212 | 367 | 183 | 135 | 38% | 14.8 | 8.8 |
| Python manual (real text) | 30 | 167 | 335 | 158 | 135 | 29% | 8.8 | 5.8 |
| Python manual (real text) | 100 | 146 | 258 | 142 | 135 | 29% | 5.4 | 3.9 |

What this shows:

- Counting every word, the merge beat keeping the large list's order in every run.
- For the 500 most common words, it wins in every row but two: the simulated data with
  exponent 0.9 at size ratios 30 and 100, where it is slightly worse.
- On the real text it closes about a third of the avoidable gap, so there is room to
  improve. Giving the small list twice its usual say helps there (`w=2` in
  `results/order_rmse.csv`) but hurts on the simulated data. How much say the small list
  should get is still an open question.

Run it with `python experiments/order_rmse.py` (about a minute).

## Many small merges into a running total

```python
from powerlaw_merge.running import RunningTotal

first = merge(large_words, small_words)
total = RunningTotal(first.items, first.weights)
total.add(next_small_list)      # repeat for every small list
total.items, total.report()     # report().weight near 0: the small lists look unrepresentative
```

The danger with many small merges is that they slowly pull the order away from the truth.
`RunningTotal` guards against this. It adds all the small lists together, compares them
with the starting list, and asks whether they differ by more than chance would explain.
If not, they count in full. If they do, they count for less, and past a certain point
adding more of the same changes nothing.

In statistical terms, the starting list is a gamma-Poisson prior. The small lists'
evidence about an item with rate r is S / (1 + rho S r), where S is their combined size
and rho is how much they disagree with the starting list beyond chance.

Scores for the top 500 items after 100 small merges, with the score for every item in
brackets. Together the small lists hold twice as many words as the starting list. The
data is simulated, and each row is the average of 5 runs.

| Exponent | The small lists are | Never merge | Call `merge()` each time | Plain addition | `RunningTotal` |
|---|---|---|---|---|---|
| 1.0 | fair samples | 27.2 (3436) | 23.0 (2919) | 15.8 (2489) | 15.8 (2489) |
| 1.0 | each off in its own way | 27.2 (3436) | 32.7 (2868) | 25.0 (2596) | 25.0 (2596) |
| 1.0 | all off in the same way | 27.2 (3429) | 231.0 (3602) | 195.1 (3849) | 27.1 (3316) |
| 1.2 | fair samples | 28.1 (4011) | 18.7 (3240) | 16.3 (3004) | 16.3 (3004) |
| 1.2 | each off in its own way | 28.1 (4021) | 23.9 (3515) | 22.7 (3326) | 25.0 (3354) |
| 1.2 | all off in the same way | 28.1 (3885) | 99.2 (3627) | 161.2 (3772) | 27.8 (3675) |

What this shows:

- **Fair samples:** the small lists help, and `RunningTotal` uses them fully.
- **All off in the same way:** plain addition goes badly wrong, from 27 places off to 195
  at exponent 1.0. `RunningTotal` stays at 27.
- **Each off in its own way:** the errors mostly cancel out. `RunningTotal` can be a
  little too careful here (25.0 against 22.7 at exponent 1.2).

`RunningTotal` trusts the starting list. If the language really changes over time, it
resists that too. It has not been tested on real text yet.

Run it with `python experiments/stream.py` (about 3 minutes).

## When the large list is 10,000 to 100,000 times bigger

How far can small lists move the top 500 words of a huge list, if every small list is off
in the same way and nothing guards against it? What matters is their combined size:

| Combined size of the small lists | Top 500 words move by about |
|---|---|
| 1% of the large list | 3 places |
| 10% | 20 places |
| 100% | 102 places |

- **One small merge changes nothing** in the top 500 at either ratio.
- At 10,000 times bigger, it takes about 100 small merges to reach 1%. At 100,000 times,
  it takes about 1,000.
- For small amounts, a rule of thumb is d T S / (sqrt(3) alpha) places for the top T
  words. S is the combined size as a fraction, alpha is the exponent, and d is how far
  off the small lists are (1.3 here). It gives 3 places at 1%, but overestimates beyond
  that.

The data is simulated: 100,000,000 words, exponent 1.2. See
`experiments/extreme_ratio.py` and `results/extreme_ratio.csv`.

## Test on two books: Pride and Prejudice and Alice in Wonderland

Each book's words were counted and ranked, the counts were thrown away, and the two lists
were merged. The merged order was then compared with the true order, made by adding up
the real counts from both books.

| | Pride and Prejudice | Alice's Adventures in Wonderland | Combined |
|---|---|---|---|
| Words | 122,141 | 26,693 | 148,834 |
| Different words | 6,346 | 2,632 | 7,396 |

**In short:** the merge gets common words nearly right, but badly misplaces words that
belong to only one of the books.

### Scores

Roughly how many places off, lower is better. Averages of 20 runs that differ only in how
tied words are ordered.

| Method | Top 100 words | Top 500 words | All 7,396 words |
|---|---|---|---|
| Keep the large list's order | 629.0 | 919.6 | 1209 |
| Rank fusion | 26.1 | 104.9 | 1111 |
| **Merge, lists only** | 11.0 | 156.8 | 931 |
| **Merge, book sizes given** | 7.5 | 73.6 | 802 |
| Best possible | 0.2 | 1.8 | 516 |

- **Top 100:** the merge is clearly best. Its top ten are the right ten words, each within
  two places.
- **Top 500:** with only the lists, the merge loses to rank fusion (157 against 105).
  When it is told how long each book is, it wins (74).
- **All words:** the merge wins, but every score looks bad because thousands of rare words
  are tied. Even a perfect method would score 516.

### Two examples of one word hurting the score

Most words land close to the right place. Half of the top 100 are within 2 places, and
half of the top 500 are within 13. A few words are far off, and because the score squares
each miss, they cause most of the error. Both examples come from a single run
(`results/books_words.csv`), so its scores differ slightly from the averages above.

**Example 1: "alice" and the top 100**

```
                     Pride and Prejudice   Alice    Combined
times used                             0     386         386
place in the list                 absent    10th    true: 58th

merged place: 153rd                 95 places too low
```

*What went wrong:* "alice" is one of the most common words in its own book, but it is missing
from the longer one. The merge has only its place in the shorter book to go on, and it
underestimates how much that place is worth. So "alice" ends up beside words that were
used only 116 to 162 times.

*Effect on the score:* this one word causes **72% of the top-100 error**. Without it, the
score drops from 11.2 to 5.9.

**Example 2: "rabbit" and the top 500**

```
                     Pride and Prejudice   Alice    Combined
times used                             0      47          47
place in the list                 absent   102nd   true: 389th

merged place: 1,953rd               1,564 places too low
```

*What went wrong:* the same thing, but further down the list, where many words have nearly
the same count. Being underestimated there drops a word past hundreds of others. "rabbit"
ends up beside words that were used only 7 to 15 times.

*Effect on the score:* this one word causes **19% of the top-500 error**. "mouse" and
"dormouse" are off in the same way, and the three together cause 53%. Without the ten
worst words, the score drops from 163 to 49. Nine of those ten never appear in
*Pride and Prejudice*, and the tenth appears once.

### More words from the same run

| Word | True rank | Merged rank | Merged rank, book sizes given |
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

### Is the merge broken, or are the books too different?

Mostly the books. As a check, both books were shuffled together and split into two parts
of the same sizes as before. Now both lists come from the same mix of words:

| Method | Top 100 words | Top 500 words | All 7,396 words |
|---|---|---|---|
| Keep the large list's order | 1.9 | 17.9 | 799 |
| Rank fusion | 2.9 | 33.8 | 870 |
| **Merge, lists only** | 1.2 | 5.7 | 610 |
| **Merge, book sizes given** | 1.1 | 7.6 | 688 |
| Best possible | 0.2 | 1.8 | 516 |

The merge's top-500 error falls from 157 to about 6. The method assumes that a word is
missing from the small list because that list is short. With two different books, words
are often missing because the authors wrote about different things.

This was a deliberately hard test. The method is meant for two samples of the same kind
of data, with one at least ten times larger. Here the books differ, and the ratio is only
4.6. `RunningTotal` was not used, because it is built to resist a small list that differs,
and here the goal was the plain total of both books.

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

## A second way to score: Kendall's tau

[Kendall's tau](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient) looks
at pairs of words and asks how often the two orders agree on which comes first. 1 is
perfect agreement and 0 is no better than chance, so here **higher is better**. A few badly
placed words matter much less than they do in the main score. Averages of 10 runs.

| Data | Size ratio | Keep large list's order | Rank fusion | Merge | Merge, sizes given |
|---|---|---|---|---|---|
| simulated, exponent 0.9 | 10 | 0.915 | 0.751 | 0.948 | 0.957 |
| simulated, exponent 0.9 | 30 | 0.946 | 0.812 | 0.959 | 0.962 |
| simulated, exponent 0.9 | 100 | 0.960 | 0.896 | 0.963 | 0.965 |
| simulated, exponent 1.0 | 10 | 0.903 | 0.777 | 0.944 | 0.937 |
| simulated, exponent 1.0 | 30 | 0.933 | 0.838 | 0.947 | 0.944 |
| simulated, exponent 1.0 | 100 | 0.947 | 0.903 | 0.951 | 0.951 |
| simulated, exponent 1.1 | 10 | 0.877 | 0.787 | 0.925 | 0.903 |
| simulated, exponent 1.1 | 30 | 0.908 | 0.842 | 0.925 | 0.918 |
| simulated, exponent 1.1 | 100 | 0.920 | 0.891 | 0.925 | 0.924 |
| simulated, exponent 1.3 | 10 | 0.802 | 0.752 | 0.850 | 0.833 |
| simulated, exponent 1.3 | 30 | 0.832 | 0.792 | 0.849 | 0.846 |
| simulated, exponent 1.3 | 100 | 0.844 | 0.826 | 0.850 | 0.849 |
| Python manual (real text) | 10 | 0.908 | 0.822 | 0.923 | 0.905 |
| Python manual (real text) | 30 | 0.931 | 0.855 | 0.936 | 0.937 |
| Python manual (real text) | 100 | 0.941 | 0.899 | 0.943 | 0.944 |

- With only the lists, the merge beats both simple methods in every row.
- Giving the sizes does not reliably help. On the real text at ratio 10, it is slightly
  worse than keeping the large list's order.

About the data: the simulated large list has 1,000,000 words drawn from 50,000 possible
ones. The real text is the Python manual that ships with Python, about 75,000 words, split
at random. Tied words are shuffled before the counts are removed, so the order gives
nothing away.

## Research notes

### What the experiments showed

1. **The two lists together reveal more than either one alone.** A ranked list does not
   show how much data is behind it. Which words from the large list also appear in the
   small one does.
2. **The model needs a limited vocabulary.** The first version did not have one and often
   did worse than keeping the large list's order. Adding it fixed that.
3. **Overlap says little about the most common words.** They appear in both lists, so
   their presence is no clue to how steeply their frequency falls.
4. **A perfect score is not zero.** Tied words have no true order, so compare each score
   with the best possible one.
5. **A few words can decide the score.** In the two-book test, one word caused 72% of the
   top-100 error.
6. **How much say the small list gets matters.** No fixed setting worked everywhere.
7. **Judge small lists together, not one at a time.** Each one's bias looks harmless
   alone. Only when they are added up does it show.
8. **Do not call `merge()` over and over.** Each call forgets how much data came before.
   Use `RunningTotal`.
9. **For a huge starting list, one small merge hardly matters.** Their combined size
   does, from about 1% of the large list upwards.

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
replacing the single exponent, which the real text also seems to need.

### Not tested yet

- Running totals on real text or network data; those results are synthetic only.
- `RunningTotal` with more than 100 small lists.
- Real change over time, which `RunningTotal` resists just as it resists bias.
- The author's earlier scaling result, which is not in this repository yet.

## Next steps

1. Find a rule for how much say the small list should get, using only the two lists. Words
   found in only one list, like "alice" and "rabbit", are the first case to fix.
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
