# The answer moves. Where does it land?

The public [river passage](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=zh&sample=river) asked where someone set off. The first Effect reader chose the season. An English [ferry question](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) succeeded. These two demonstrations prompted a retrospective count on the [previously scored MLQA pages](../README.md). Neither demonstration contributes to the totals.

## Two questions, same pixels

Every article in this comparison has two questions with no common correct span. The counts below pool **three runs on the same articles**. The units in the last five columns are article–run pairs. A companion hit means at least one answer points exactly at the other question’s reference. Switching both would count as one such pair. The columns overlap.

| Language | Fit | Articles × runs | Both exact | Neither exact | Same interval twice | Companion hit | Both switched |
|---|---|---:|---:|---:|---:|---:|---:|
| English | Effect | 188 × 3 | 70 | 229 | 21 | 18 | 0 |
| English | Detached | 188 × 3 | 66 | 223 | 15 | 12 | 0 |
| Chinese | Effect | 325 × 3 | 13 | 827 | 87 | 16 | 0 |
| Chinese | Detached | 325 × 3 | 16 | 830 | 78 | 14 | 0 |

In Chinese, Effect gave different answers 888 times. It answered both questions correctly 4, 5 and 4 times in the three runs. On the 31 Chinese articles with two distinct time, place or person markers, the corresponding total was three successes across 93 attempts. These wording labels have no standing as semantic annotations. A question beginning with “who” can have a team as its answer.

## One question per passage

Each cell below counts exact intervals across the same three training seeds. Erasure removes question ink and preserves the space allocated to it.

| Wording | Articles | Effect | Erased | Detached | Erased |
|---|---:|---:|---:|---:|---:|
| English, all | 498 | 459 | 54 | 467 | 64 |
| English, time | 70 | 81 | 9 | 82 | 16 |
| English, place | 52 | 57 | 3 | 57 | 5 |
| English, person | 52 | 60 | 12 | 60 | 10 |
| Chinese, all | 705 | 159 | 34 | 133 | 34 |
| Chinese, time | 101 | 22 | 0 | 14 | 0 |
| Chinese, place | 59 | 11 | 2 | 6 | 3 |
| Chinese, person | 77 | 17 | 11 | 12 | 13 |

Of the 177 Chinese place attempts, Effect found one correct edge on 17 and overlapping ink with neither edge on 36. It missed every acceptable interval completely on 113. Even perfect boundary repair confined to overlapping answers could reach at most 64/177 here. This suggests training the visual encoder to distinguish relevant sites throughout the page, then measuring both edges and the complete selection. Penalizing identical answers alone would leave most errors untouched.

[Plan and scope](plan.md) · [Counts by run](result.json) · [Pattern rules](../../../../research/ilm_question_pattern.py) · [Recount](../../../../research/inspect_ilm_questions.py). All cases, including those with no unique marker, remain in the overall rows. The code authenticates the saved labels and both sets of article identifiers, then verifies intact and erased totals for each run. No model was called. Because the previous aggregate scores and two demonstrations motivated this check, the categories describe failure modes on familiar benchmarks.
