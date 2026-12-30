# Reading a page before choosing it

The 2B visual index put the right page among its first five for 67 of 72 questions on nine books. The 8B writer could therefore do more than answer from the first suggestion. When asked to compare each of the five pages with the pictured question, it selected 66 of those 67 pages. **The number of questions with both the right page and a correct answer rose from 52 to 63.** The extra comparisons took a median 4.80 seconds per question on one RTX 4090 D.

The same procedure gave 32 fully supported answers out of 112 on longer reports. We offer the five-page comparison as a deliberate choice for a single book. [How to compare pages](../../../docs/ilm-client.md#compare-five-pages-of-a-book).

## Page, answer and both

The writer always receives the original question, even in the control where the page selector receives the next question. In that control the list of five stays fixed. “First” uses the original picture rank directly. “Compare” uses the mean of two opposite-order logit contrasts, less the log of the one-based retrieval rank. This removes a fixed preference for one letter. The alternatives can still change how the model reads the page. “No rank” omits the subtraction.

| Selection | Book page | Answer | Both /72 | Report page | Answer | Both /112 |
|---|---:|---:|---:|---:|---:|---:|
| First | 54 | 55 | 52 | 63 | 36 | 29 |
| Compare | 66 | 64 | 63 | 73 | 42 | 32 |
| No rank | 66 | 64 | 63 | 72 | 41 | 32 |
| Next question | 27 | 32 | 26 | 39 | 22 | 16 |

The original [book](../reading-paths/) and [long document](../long-documents/) readings use different answer criteria. We keep those criteria and denominators, including three impossible addresses on the reports. For reports, 91 cited pages appeared among the first five and 73 of those were selected. Of the 42 matching answers, ten came from a page other than the one in the annotation. A string match alone cannot establish the origin of the answer.

## Paired evidence

On books the comparison gained 11 joint matches and lost none against First. The change was +15.28 percentage points (95% interval +8.33 to +23.61). On page choice alone it gained 12 and lost none. Joint accuracy also rose against the displaced question by 51.39 points (+40.28 to +62.50). Each of the nine titles contributed eight questions.

| Book identifier | Page available in five | Both with First | Page with Compare | Both with Compare |
|---|---:|---:|---:|---:|
| ayto | 8 | 7 | 8 | 7 |
| dou | 6 | 4 | 6 | 5 |
| evolution-2 | 8 | 7 | 8 | 8 |
| evolution-supplement | 8 | 7 | 8 | 8 |
| illustrated | 7 | 5 | 6 | 6 |
| jin-affix | 8 | 7 | 8 | 8 |
| jin-root | 7 | 4 | 7 | 7 |
| new-oriental | 8 | 6 | 8 | 8 |
| thousand | 7 | 5 | 7 | 6 |

Giving the 64 reports equal weight, joint accuracy rose from 24.22% to 28.13% (+3.91 points, −1.56 to +10.16). Six questions improved and three regressed. The page difference was +10.16 points (−0.78 to +21.09). The contrast against displaced questions was positive (+14.84 points on the joint measure, +7.81 to +22.66). The [specified criteria](protocol.md) for a recommendation on reports failed. We used 10,000 paired draws within each book or across whole reports. The intervals are unadjusted. These questions were already used in the earlier studies. The nine books are familiar. Pretraining exposure of both external models is uncertain.

## Cost of checking the alternatives

The [comparison](votes.json) used 920 question and page pairs and 920 controls. The medians per pair were 0.952 and 0.951 seconds respectively. On ten pairs, sharing the common visual prefix instead of two independent evaluations gave medians of 0.964 and 1.808 seconds. All ten signs agreed but only four margins were numerically identical. The maximum absolute change was 0.1875 in logit units. This is a check on those ten pairs, with no guarantee for close choices.

The [writer](write.json) reused 244 verified replies and made 85 new calls (median 1.54 seconds). The resulting 329 distinct calls cover all 736 requested readings. Page indexing, equipment startup and browser time are outside the quoted medians. The vote run including controls took 1,878 seconds, with 491 kJ on the board counter. The additional writer run took 206 seconds and measured 33 kJ. These totals refer to experiment intervals, including model loading, and exclude the earlier index and archived calls. They do not estimate energy per delivered answer.

The [closure](seal.json) ties decisions to input pixels and returned glyphs. The [paired analysis](result.json) and [independent calculation](check.json) agree on 736 comparisons, 1,688 returned positions and 18 intervals. [Scoring and checks](../../../research/reading_evidence/) · [Page decision](../../../equisymbol/document_eye/evidence.py). The local books, question and answer wording, individual document addresses and model weights remain private.
