"""Samples for experiments, and the step that removes the counts."""
from collections import Counter
import re

import numpy as np


def synthetic(alpha, vocabulary, tokens, rng):
    """Counts of a multinomial sample from an exact, finite power law."""
    p = np.arange(1, vocabulary + 1, dtype=float) ** -alpha
    draw = rng.multinomial(tokens, p / p.sum())
    return Counter({i: int(c) for i, c in enumerate(draw) if c})


def python_reference_tokens():
    """Words of the Python language reference, which ships with Python (pydoc)."""
    from pydoc_data.topics import topics
    return re.findall(r"[a-z]+(?:'[a-z]+)?", " ".join(topics.values()).lower())


def strip_counts(counts, rng):
    """Items by falling count, with ties in random order so that no count leaks."""
    items = list(counts)
    shuffled = [items[i] for i in rng.permutation(len(items))]
    return sorted(shuffled, key=lambda w: -counts[w])
