# Method

## Problem

Two samples come from one distribution with p(r) proportional to r^-alpha. Each is
reduced to a list of distinct items, most frequent first, with the counts removed.
The large sample has at least ten times as many tokens as the small one. Recover
the order and the counts of the pooled sample.

## Why the lists still carry the scale

Rescaling r in r^-alpha only multiplies it by a constant, so the shape of a ranked
list says nothing about its sample size. The scale enters through sampling: which
items were seen at all, and how long each list is.

1. **Exponent and small-sample scale.** Walk down the large list and mark each item
   as present in or absent from the small list. With Poisson sampling,
   P(present at rank r) = 1 - exp(-kappa r^-alpha), so log(-log(1 - P)) is a straight
   line in log r with slope -alpha. A maximum-likelihood fit gives alpha and kappa.
   This is where the size difference helps: the transition falls at ranks that the
   large list has already ordered well.
2. **Vocabulary.** The expected length of the small list is the sum over r <= M of
   1 - exp(-kappa r^-alpha). Setting it equal to the observed length gives M.
3. **Large-sample scale.** The same equation for the large list, with M known, gives
   its kappa. The ratio of the two kappas is the estimated size ratio.
4. **Counts.** The number of items seen at least n times is a sum of Poisson tails.
   Inverting that gives the count at each observed rank, ties included.
5. **Merge.** Add the two reconstructed counts for each item and sort.

If the token totals are known, steps 2 and 3 use them, separately for each list.

## Known weaknesses

- Alpha comes out about 1 to 4% too high on synthetic data. The large list's ranks are
  themselves noisy, and that error feeds into the size ratio, which comes out too low.
- One exponent does not fit real text, whose curve steepens with rank. The fit sees
  the slope near the transition, and that is not the slope at the head. Head items appear in both lists, so presence and absence
  say almost nothing about the head slope. It needs an extra assumption or known sizes.
- Both samples must come from the same distribution. Topic differences between a
  training text and a test text break this.
- If no vocabulary size satisfies step 2, the solver uses the nearest limit silently.
