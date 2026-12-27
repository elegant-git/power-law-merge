"""Simple alternatives that any refinement has to beat."""


def append(large, small):
    """Keep the large list's order; put items found only in the small list last."""
    seen = set(large)
    return list(large) + [w for w in small if w not in seen]


def reciprocal_rank(large, small, k=60):
    """Reciprocal rank fusion, which ignores the difference in sample size."""
    score = {}
    for items in (large, small):
        for r, w in enumerate(items, 1):
            score[w] = score.get(w, 0.0) + 1.0 / (k + r)
    return sorted(score, key=score.get, reverse=True)
