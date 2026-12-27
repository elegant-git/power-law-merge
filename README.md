# power-law-merge

Merge two frequency-ranked lists, such as the words of a large and a small text, after
the counts have been removed. The output is one merged ranking with reconstructed
counts. It is meant for data that roughly follows a power law, where one sample is at
least ten times the size of the other.

**Status:** working baseline. Ordering is good. Reconstructed counts are good on
synthetic data and poor on real text.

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
m.items, m.counts, m.frequencies, m.alpha, m.size_ratio
```

## How it works

The order alone does not show the scale, but overlap and list length do. How quickly
the large list's items stop appearing in the small list gives the exponent and the small
sample's scale. The list lengths then give the vocabulary and the size ratio.
Details are in [docs/method.md](docs/method.md).

## Results

Means of 10 runs. *Order* is Kendall's tau-b against the true pooled counts (higher is
better). *Count error* is the token-weighted geometric mean factor between
reconstructed and true counts (1.00x is perfect). *Append* keeps the large list's order and adds
new items at the end. *RRF* is reciprocal rank fusion. Ties are shuffled before the
counts are removed, so the order leaks nothing.

| Data | True ratio | Estimated ratio | Alpha | Order: append | Order: RRF | Order: merge | Order: merge, sizes known | Count error | Count error, sizes known |
|---|---|---|---|---|---|---|---|---|---|
| synthetic a=0.9 | 10 | 4.8 | 0.93 | 0.915 | 0.751 | 0.948 | 0.957 | 1.91x | 1.07x |
| synthetic a=0.9 | 30 | 15.9 | 0.91 | 0.946 | 0.812 | 0.959 | 0.962 | 1.93x | 1.05x |
| synthetic a=0.9 | 100 | 45.3 | 0.92 | 0.960 | 0.896 | 0.963 | 0.965 | 2.19x | 1.06x |
| synthetic a=1.0 | 10 | 6.0 | 1.03 | 0.903 | 0.777 | 0.944 | 0.937 | 1.53x | 1.11x |
| synthetic a=1.0 | 30 | 16.9 | 1.04 | 0.933 | 0.838 | 0.947 | 0.944 | 1.61x | 1.12x |
| synthetic a=1.0 | 100 | 56.0 | 1.03 | 0.947 | 0.903 | 0.951 | 0.951 | 1.68x | 1.08x |
| synthetic a=1.1 | 10 | 6.6 | 1.15 | 0.877 | 0.787 | 0.925 | 0.903 | 1.32x | 1.13x |
| synthetic a=1.1 | 30 | 20.7 | 1.13 | 0.908 | 0.842 | 0.925 | 0.918 | 1.30x | 1.09x |
| synthetic a=1.1 | 100 | 69.8 | 1.13 | 0.920 | 0.891 | 0.925 | 0.924 | 1.36x | 1.08x |
| synthetic a=1.3 | 10 | 7.8 | 1.36 | 0.802 | 0.752 | 0.850 | 0.833 | 1.18x | 1.11x |
| synthetic a=1.3 | 30 | 23.8 | 1.35 | 0.832 | 0.792 | 0.849 | 0.846 | 1.16x | 1.09x |
| synthetic a=1.3 | 100 | 79.2 | 1.32 | 0.844 | 0.826 | 0.850 | 0.849 | 1.22x | 1.07x |
| python reference | 10 | 25.3 | 1.37 | 0.908 | 0.822 | 0.923 | 0.905 | 5.93x | 2.65x |
| python reference | 30 | 68.9 | 1.21 | 0.931 | 0.855 | 0.936 | 0.937 | 4.28x | 1.89x |
| python reference | 100 | 139.5 | 1.02 | 0.941 | 0.899 | 0.943 | 0.944 | 1.89x | 1.41x |

Synthetic data has 1,000,000 tokens in the large sample and a 50,000-item vocabulary.
The real text is the Python language reference that ships with Python (about 75,000
words). Its words are split at random, so both parts follow the same distribution.

- Without sizes, the merge orders items better than append in every row.
- With sizes known, counts improve, but on real text at ratio 10 the order is slightly
  worse than append.
- The estimated size ratio is too low on synthetic data and too high on real text.

## Next steps

1. Write up the existing scaling result in [docs/prior_result.md](docs/prior_result.md)
   and check it against step 1 of the method.
2. Replace the single exponent with a two-slope or Zipf-Mandelbrot curve for real text.
3. Correct the bias in alpha caused by noise in the large list's ranks.
4. Test on a full textbook split by chapter, where the two parts differ in topic.
5. Add confidence intervals for alpha and the size ratio.
