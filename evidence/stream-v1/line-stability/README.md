# How much can the internal scores change before a line changes?

On 192 lines of unfamiliar Chinese print, Hands read 39 correctly. A correct line had a higher stability score than an incorrect one in 80.54% of comparisons, counting ties by halves. Using the weakest frame alone gave 76.15%. The gain was 4.39 percentage points (paired 95% interval −0.71 to 10.35). Of the 96 lines ranked safest, the stability score retained 63 errors, the frame gap 64. **The measure fails the criterion for directing review.** A reading can be stable and wrong.

[Design](protocol.md) · [Mathematical argument](method.md) · [Lean check](kernel.json) · [Complete results](result.json) · [Camera training](../writing-hands/)

## Which alternatives change a word?

A path through a line assigns one address to each frame. It merges repeated addresses, then removes the blank. Changing a single high-scoring address can leave the word intact. Consider the least score budget that permits a different transcription. The budget of a path is its largest departure from the best frame score. The [local test](../../../equisymbol/line_stability.py) needs only changes at one or two adjacent frames and the top five addresses in each. At the budget it supplies an actual path to a different reading. Below it no combination of permitted changes, anywhere on the line, can change the string. For perturbations of the individual log scores in either direction the corresponding radius is half this budget.

The full alphabet has 8,288 entries per frame. We checked 589,824 frames on 3,072 lines, covering four readers on the same 768 strips. All 3,072 expanded paths reproduced their original decisions. An [independent forward scan](../../../research/line_stability/run.py) considered all addresses at lower cost and replayed the proposed changes at the boundary. The budget exceeded the smallest frame gap on 886 lines. The returned alternative changed two adjacent addresses on 33 lines. The shortlist scan took 1.005 seconds and the independent check 11.725 seconds. Selecting and copying the five addresses took 0.196 seconds. These timings exclude network evaluation and are specific to the two implementations.

## Previously studied groups

Each row contains 192 lines. Wider counts cases with budget above the minimal frame gap. Two counts returned witnesses involving two adjacent addresses. Gap and Budget give ranking probabilities, with the last two columns showing errors when keeping the top 96 under each measure. Ranking requires examples from both classes. All previously studied cameras, successes and failures are included.

| Camera | Text | Type | Exact | Wider | Two | Gap | Budget | Errors by gap | Errors by budget |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Hands | passage | earlier | 186 | 131 | 6 | 0.824 | 0.971 | 0 | 0 |
| Hands | passage | UKai | 39 | 33 | 3 | 0.762 | 0.805 | 64 | 63 |
| Hands | shuffled | earlier | 154 | 19 | 0 | 0.925 | 0.941 | 2 | 1 |
| Hands | shuffled | UKai | 2 | 2 | 0 | 0.682 | 0.679 | 94 | 94 |
| Original | passage | earlier | 191 | 175 | 12 | 0.942 | 0.995 | 0 | 0 |
| Original | passage | UKai | 0 | 14 | 0 | — | — | 96 | 96 |
| Original | shuffled | earlier | 186 | 89 | 1 | 0.956 | 0.984 | 0 | 0 |
| Original | shuffled | UKai | 0 | 1 | 0 | — | — | 96 | 96 |
| Predict | passage | earlier | 188 | 127 | 2 | 0.870 | 0.988 | 0 | 0 |
| Predict | passage | UKai | 41 | 35 | 0 | 0.791 | 0.849 | 61 | 59 |
| Predict | shuffled | earlier | 165 | 11 | 0 | 0.870 | 0.880 | 1 | 1 |
| Predict | shuffled | UKai | 5 | 1 | 0 | 0.767 | 0.766 | 92 | 92 |
| Print | passage | earlier | 192 | 165 | 8 | — | — | 0 | 0 |
| Print | passage | UKai | 0 | 7 | 0 | — | — | 96 | 96 |
| Print | shuffled | earlier | 187 | 75 | 1 | 0.943 | 0.982 | 0 | 0 |
| Print | shuffled | UKai | 0 | 1 | 0 | — | — | 96 | 96 |

The primary interval uses 10,000 paired line resamples. All resamples contained both classes. The two type groups use different lines. No error rate here refers to response meaning, recognition of an unencoded shape, boundary boxes, arbitrary changes to source pixels or network weights.
