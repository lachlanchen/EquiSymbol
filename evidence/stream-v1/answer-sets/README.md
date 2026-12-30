# When a question needs a list

[Plan](protocol.md) · [Loss and training](learning.md) · [Analysis and proofs](grouping.md) · [Results](result.json) · [Recount](check.json)

A single request can have several answers on a page. A phrase can also occur more than once. An answer listing the same name three times because it appears three times on the page is rarely useful. Our reader estimates a rate at each bounded interval. It combines the rates of intervals showing the same sequence of glyphs, decides which phrases to return, and retains one actual source location for each. A phrase need not have a Unicode spelling. Only a legible reply receives wording credit.

Both bilingual fits saw the same [57,998 questions](roster.json) from [MultiSpanQA](https://aclanthology.org/2022.naacl-main.90/) and [DuReader](https://aclanthology.org/W18-2605/). First trains on the earliest location for each requested phrase. Pooled learns that at least one location for that phrase must fire. For both fits the final action is the most likely set under the independent proposal law. It can include no phrases at all. No number of answers, language or source identifier accompanies an evaluation request. Both use the same 31,612,127 parameters including the optical reader. Updating 22,185,959 parameters took [569.5](first.json) and [570.3 seconds](pooled.json) for the fit loops on one RTX 4090 D. Each fit made 10,209 updates and reached 6.76 GiB of allocated device memory.

## Complete responses and credit for individual parts

The main view shows the page and the question in two separate pictures. All questions count, including 22 English and 24 Chinese multi-part requests that could not be printed. F1 is the mean across questions, with each response assessed against one complete reference set. The multiple-answer subsets are contained in the broader collections.

| Scope | Requests | First, exact | Pooled, exact | First F1 | Pooled F1 | Pooled F1, JPEG | Pooled F1, typed |
|---|---:|---:|---:|---:|---:|---:|---:|
| English, multiple | 653 | 157 | 168 | .453 | .463 | .462 | .486 |
| Chinese, multiple | 1,038 | 41 | 51 | .245 | .262 | .260 | .278 |
| English, expanded | 1,959 | 960 | 967 | .572 | .574 | .574 | .603 |
| Chinese, all | 2,675 | 470 | 482 | .318 | .330 | .328 | .346 |

For exact lists, Pooled changed 18 misses to hits and lost 7 hits on English. The gain was 1.68 percentage points (95% interval 0.15 to 3.22). On Chinese it gained 19 and lost 9, a change of 0.96 points (0 to 1.93). The training effect cleared the specified lower bound only in English. Intervals use 10,000 paired resamples of passage groups with no multiplicity adjustment.

At inference, combining repeated addresses raised Pooled's part F1 by .0024 (−.0001 to .0056) in English and .0353 (.0278 to .0434) in Chinese over thresholding each occurrence separately. Restricting the same scores to at most one answer gave .292 and .147. Changing just the pictured question reduced F1 by .438 and .202. Changing the page reduced it by .461 and .261. The model uses both inputs, yet it still omits many requested items.

## Where the remaining errors occur

* On earlier matched sets of 256 multi-part questions per language, complete answers rose from 12 to 66 in English and 0 to 14 in Chinese relative to the previous conditional reader. The gains were 21.1 percentage points (16.0 to 26.2) and 5.5 points (2.7 to 8.2). On the other 397 English and 782 Chinese development questions, the new reader gave 102 and 37 complete replies.
* On 653 English questions with an empty reference, Pooled correctly returned no answer 531 times. An input error cannot count as a correct refusal.
* Of 1,038 Chinese lists, 591 had all requested strings from at least one annotation visible in the bounded text under the occurrence test. On those questions the model scored .355 F1 and 50 exact. On the other 447 it scored .139 and one exact. The scorer allows case, space and punctuation differences that the literal visibility check can miss. Each Chinese input contains at most the first 300 characters from each of four documents. A reference can draw on more.
* Reading the supplied text at the same predicted locations in place of the output glyphs changes Chinese exact from 51 to 52. Even among printable requests the reader produced an empty set for 342 nonempty Chinese lists. A better transcription of the selected spans cannot supply omitted items.

The combined reader missed the required .35 Chinese part F1. **No change to the default.** Tests are on development material, including earlier study questions. Wording checks may reject paraphrases and do not establish that an explanation is correct.

## Reproduction

The [picture inventory](pictures.json), [First outputs](read-first.json), [Pooled outputs](read-pooled.json) and [joint verification](seal.json) bind the original rates, cuts and replies locally. The independent [recount](check.json) checks 46,340 requests across two fits, five conditions and 4,634 questions, with 139,020 action scores. Pooled's timed clean reads had a median of 16.1 ms and 95th percentile of 33.9 ms, including answer packet construction with the model loaded. These are serial measurements on the workstation, excluding preparation, loading and unprintable requests. Source materials and weights remain private. The [implementation](../../../research/answer_sets/), [rate law](../../../equisymbol/set_reading.py) and [optical interface](../../../equisymbol/set_reader.py) share the same visible witness convention.
