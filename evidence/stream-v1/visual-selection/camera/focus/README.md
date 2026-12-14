# Reading a quote when the letters have to be cut from a page

An automatic crop removes margins, can split punctuation, and sometimes includes ink from the next character. We swapped in a reader adapted to these crops while leaving the answers, automatic cuts, language models and trained location networks unchanged. The English result improved most on damaged pages. Chinese gains were uncertain.

| Reader | English original → adapted | Chinese original → adapted |
|---|---:|---:|
| Native, clean | 72 → 83 / 192 | 29 → 32 / 152 |
| Native, damaged | 16 → 75 / 192 | 28 → 30 / 152 |
| Partner, clean | 102 → 108 / 192 | 30 → 32 / 152 |
| Partner, damaged | 60 → 107 / 192 | 34 → 38 / 152 |

These are [coverage scores](../plan.md) on controlled renderings of 172 MLQA articles with two questions each. For an accepted answer at any occurrence the selected cuts have to capture at least 90% of each answer character's ink and at most 10% of any other character's. Among all 192 English responses on damaged pages the adapted native reader scored 75 for coverage, 70 for strict full-ink agreement and 58 in a separate exact spelling check.

Pooling both impressions of each English article, the native gain was 18.23 percentage points (95% paired interval 13.02 to 23.70), and the partner gain was 13.80 (9.11 to 18.23). In Chinese the intervals spanned zero, with gains of 1.64 (−1.97 to 5.26) and 1.97 (−1.97 to 6.58) respectively. Exact pixel matching removed the remaining question-letter errors in this comparison, but left the totals unchanged. The [criteria](design.md) for a change to the live reader were not met.

Out of 384 English and 304 Chinese queries the original cuts admit a valid interval for 372 and 303. Most remaining mistakes thus occur **after** a correct selection is already possible. See the [prepared images and layouts](material.json), [inference record](freeze.json), [outcomes](result.json), [recount](verification.json) and [training on automatic cuts](../../../reading-layer/crops/).
