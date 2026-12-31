# Different questions about the same numbers

Places answered **285 of 947** pictured questions exactly. Disabling arithmetic left 241. It was much less reliable when a similar question on the same page called for a different answer. Only **9 of 117** pairs received two exact replies.

We used the [human-written DROP contrast set](https://github.com/allenai/contrast-sets/tree/e2b87316ba7b30093bc9ffbc340e6550cab79f67/DROP) from [Gardner and colleagues](https://aclanthology.org/2020.findings-emnlp.117/). Every processed request uses the [same Places weights](../paragraph-arithmetic/). The reader receives two strings which it renders to marks, or two independent images set in a different typeface. It can quote text, print a literal or a number, or select a calculation. The question changes. The passage stays available. Neither the previous answer nor an answer list enters the model.

## What the reader wrote

All 75 passages and 947 questions remain in the denominator. One passage and 92 questions recur in the original DROP training split. In its development split, 35 questions recur and no passages recur. Neither split repeated an exact passage–question pair. New passage excludes overlaps with either collection after folding case and whitespace. Exposure during other pretraining is unknown.

| Set | Questions | Passages | Typed exact | F1 | Pictured exact | F1 | Single exact | Masked exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 947 | 75 | 292 | 35.95 | 285 | 35.22 | 285 | 241 |
| New passage | 939 | 74 | 285 | 35.51 | 278 | 34.77 | 278 | 236 |
| Number | 452 | 60 | 159 | 35.47 | 151 | 33.70 | 151 | 106 |
| Reachable absent value | 75 | 33 | 23 | 30.67 | 21 | 28.00 | 21 | 0 |

Exact columns count matches. F1 is on a scale of 0 to 100. The last two columns use pictures. Single selects the strongest individual arithmetic route. Masked disables addition, absolute difference and complement at the same weights. Reachable absent values exclude literal answers and printed numbers and require an available calculation on the visible marks. A correct value may have an incorrect rationale.

The change in exact answers from typed to pictured was -0.74 [-1.74, 0.13] percentage points and the contribution of arithmetic on pictures was 4.65 [2.85, 6.52] points. Intervals resample whole passages 10,000 times using the [predeclared method](protocol.md).

| Pictured action | Used | Exact |
| --- | ---: | ---: |
| complement | 8 | 2 |
| difference | 142 | 45 |
| error | 5 | 0 |
| literal | 161 | 59 |
| quote | 575 | 167 |
| read | 7 | 3 |
| sum | 49 | 9 |

## Consistency when the question changes

Of 623 original identifiers, 131 have multiple released variants. The reader answered every variant correctly for 6 identifiers with typed input and 6 as pictures. This measure omits the original hidden test answer.

For each passage and identifier take the first pair whose questions differ and whose accepted answers do not overlap. This leaves 117 of 132 groups with multiple questions. An answer held fixed across a pair can earn at most one match. Matched and Swapped count answers out of twice the number of pairs. Both, Neither and Changed count pairs. Changed requires two different readable replies.

| Subset | Inputs | Pairs | Passages | Matched | Swapped | Both | Neither | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Typed | 117 | 45 | 59 | 56 | 9 | 67 | 88 |
| All | Pictures | 117 | 45 | 58 | 55 | 9 | 68 | 87 |
| Numbers | Typed | 26 | 13 | 18 | 4 | 4 | 12 | 16 |
| Numbers | Pictures | 26 | 13 | 17 | 4 | 3 | 12 | 16 |

The joint success rate on pictures was 7.69 [2.78, 13.40]%. The accuracy difference between matching and exchanging the two questions’ answers was 1.28 [-10.65, 13.00] points. This is a diagnostic on the same emitted answers. On all 117 pairs the pictured reader had 58 exact matches in the original assignment and 55 after exchange. The difference includes zero in its interval. Among 26 pairs of numerical questions it had 17 and four. Only three of those pairs had two correct replies. This smaller subset spans 13 passages. The result does not satisfy the primary requirements on all pairs.

| Selection | First ID hash | Second ID hash | First action | Second action |
| --- | ---: | ---: | ---: | ---: |
| First success | 8df53214726f | 1ef4ef5488e1 | quote | quote |
| First miss | ae07208a5708 | 9efbcc9e12c4 | quote | quote |

Sample size and the benefit from arithmetic met the stated criteria. The assignment advantage and the fraction of fully correct pairs fell short. Changing the words on 87 pairs therefore gives a poor indication of whether the reader followed the new question. The typed control also answered only nine pairs completely. A larger alphabet or clearer type alone would leave that difficulty unresolved.

## Reusing a page

The native reader keeps the page’s visual states, character scores and spatial evidence. The question is newly read at each turn. Both numerical sites and the winning operation are selected again. The calculator does not carry a conversation. All emitted packets were read back and compared with the actual displayed ink. There were 0 typed and 5 pictured input failures. Starting fresh for the first and last question on each page gave 146 typed and 146 pictured comparisons. Maximum logged probability differences were 0 and 0. Peak retained optical summary beyond the page itself was 3,065,528 bytes.

The first eight pages with at least three questions supplied 24 requested readings per pass and method. Seven of the pages were printable, so only 21 readings per pass reached the model. Each sequence included opening the page and serializing all visible strips. Restore and disk writes were outside the clock. The two passes reverse the order of the readers on each page.

| Pass | Fresh, s | Shared, s | Ratio |
| --- | ---: | ---: | ---: |
| 1 | 113.33 | 23.02 | 4.92 |
| 2 | 114.09 | 20.40 | 5.59 |

The [post-run font check](coverage.json) traced all five failed requests to two occurrences of U+20A4 on one page. The pinned serif typeface lacks the lira sign. The installed sans typeface covers all code points in this set, but we did not substitute it. Removing the entire failed page from the timing totals leaves 21 completed readings on each path and ratios of 4.92 and 5.59. The two passes reuse the same pages. Their speed advantage does not qualify the session for the application because the planned comparison required every timed question to reach the reader. The interface keeps independent calls. The original model, evaluation denominator and failures are unchanged.

[Inputs](panel.json) · [Typed](typed.json) · [Pictures](pictured.json) · [Times](times.json) · [Joint release](freeze.json) · [Decisions](result.json) · [Recount of 5,682 responses and 30 intervals](verification.json) · [Code](../../../research/number_questions/)

## Installed reader

The application still uses separate calls. The [installed command check](commands.json) launched four fresh processes on the first successful and unsuccessful cases in the earlier paragraph study, covering two answers absent from both inputs and two replies on pictures. It matched the desktop and narrow browser displays on all four. The check covered all 20 output marks, the chosen operation, operand addresses, the original packet and both PNG layouts. The four calls produced 64 files in all. The first check stopped before inference because the multi-question option was ineligible. The revised verifier restricts that condition to the shared-page command. No shared call ran and the earlier decision stands. See the [independent command](../../../docs/glyphs-cli.md) and [verifier](../../../research/visual_desk/math_cli.py).
