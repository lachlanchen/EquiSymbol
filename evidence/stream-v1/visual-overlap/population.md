# Known distributions for the address calculation

This fixes the numerical realization of the [overlap protocol](protocol.md) before the first calculation on eligible pages. Use nonblank scalar addresses in each publisher OCR piece after removing its leading word boundary (▁). Treat all pieces whose label differs from O as selected. Nothing depends on recovering characters from the pixels in this check.

Let A be this mask on n marks, with m positive entries. Sort its contiguous runs in address order. Use the left half rounded up of its first longest run. Add a leftward and rightward circular shift of A by max(1, floor(m/4)). Also include A together with the first longest run of its complement, limited from the left to m extra marks. If no mark is missing, this repeats A. Use the following six events, retaining coincident events as separate draws.

| Event | Probability |
|---|---:|
| Original | 0.23 |
| Left part | 0.24 |
| Left shift | 0.13 |
| Right shift | 0.11 |
| Extended | 0.18 |
| Full page | 0.11 |

Use binary64 calculations. The exact decision is computed by summing over the six outcomes directly, in blocks of 128 sizes, without constructing an n by n count table. Compute each of the three objectives with the same scan, stable address ties and first length at equal machine score. Report any size tie and any tie where an excluded mark has the score of the last included mark. Re-evaluate each winner directly under the original law. Distinguish changes in the chosen set from strictly positive regret above a 1e−10 rounding tolerance. Separately compare a plug-in ranking with expected length and site probabilities. Compare each approach to exhaustive enumeration on small populations. Use all nonempty address sets as actions, and as possible outcomes in the general small distributions. On the real pages this calculation concerns only the **known mixture**. It requires no learned conditional distribution.
