# Does a pictured page answer the question?

[Source census](protocol.md) · [Comparison specified before fitting](learning.md) · [Theory](theory.md) · [Scores and intervals](result.json) · [Verification](verification.json)

A reader can identify the most likely passage and still have no basis for answering. We trained one additional outcome, absence, alongside the candidate quotations. This improved refusal on Chinese pages. In English the simpler confidence rule did better on the same questions. **The original reader remains the default.** The new decision hides some correct answers, and training itself reduced the number of correct quotations on previously answerable pages.

## One question should change the decision

For each mixed paragraph we paired questions in publisher order, one answerable and one unanswerable, without replacement. A success requires the correct source region for the first question and no quotation for the second. The same answerability decision for both questions must fail.

On 3,644 English pairs from 857 passages, the new model succeeded 298 times on clean pages and 270 times after reducing and compressing the page. The matched model trained on positives and calibrated by confidence succeeded 350 and 353 times. The differences were −1.43 percentage points (family bootstrap 95% interval −2.29 to −0.54) and −2.28 (−3.13 to −1.47). The Chinese panel supplied only three comparable pairs. All conditions scored zero on these three.

## Quoting when possible and declining when necessary

Both fits began at the [same checkpoint](../reading-transfer/). Each ran for 6,292 updates, with 200,876 presentations including deliberate repeats. Positive updates the ordinary quotation loss on answerable requests. Evidence assigns refusal the weight of the number of available intervals, and learns from both kinds of request. With equal zero scores this gives refusal probability one half for every page size. Both fitted systems have exactly the same number of learned parameters.

We chose a single threshold for each reader on a [separate calibration set](calibration.json), then froze responses before grading. The balanced score gives equal weight to the fraction of positives answered at the right site and the fraction of negatives correctly declined. Spelling credit is assessed independently of location.

| Language and printing | Method | Correct sites | Correct spellings | Correct refusals | Balanced sites |
|---|---|---:|---:|---:|---:|
| English clean | Original, unconditional | 2,205 / 4,058 | 1,929 | 0 / 4,180 | 27.17% |
| | Positive | 2,048 | 1,786 | 1,080 | 38.15% |
| | Evidence | 2,121 | 1,851 | 888 | 36.76% |
| English JPEG | Original, unconditional | 2,287 / 4,058 | 2,033 | 0 / 4,180 | 28.18% |
| | Positive | 2,139 | 1,901 | 998 | 38.29% |
| | Evidence | 2,217 | 1,968 | 767 | 36.49% |
| Chinese clean | Original, unconditional | 58 / 460 | 57 | 0 / 587 | 6.30% |
| | Positive | 48 | 43 | 275 | 28.64% |
| | Evidence | 51 | 49 | 359 | 36.12% |
| Chinese JPEG | Original, unconditional | 60 / 460 | 60 | 0 / 587 | 6.52% |
| | Positive | 50 | 42 | 266 | 28.09% |
| | Evidence | 47 | 44 | 372 | 36.80% |

The Evidence gain over Positive was −1.40 and −1.80 points in English (95% intervals −2.27 to −0.57 and −2.50 to −1.10) and +7.48 and +8.70 points in Chinese (+4.88 to +10.12 and +6.01 to +11.41). Intervals resample whole families 10,000 times, with both printings retained together. There are 35 English families and 1,038 Chinese families. A system that always abstains scores 50% on this balanced measure and zero on mixed pairs. The requirements for preserving answers and succeeding on paired questions matter.

At the alternative zero log odds threshold specified before evaluation, Evidence refused 2,807 and 2,749 English negatives. It retained only 1,419 and 1,540 correct English regions and 31 Chinese regions per view. Raising the refusal rate alone cannot solve the task.

## Where correct answers were lost

On the [earlier answerable collection](../visual-reading/), the original reader returned 336 correct regions in 1,024 clean requests. Training with the new objective gained 21 and lost 67, leaving 290 correct proposals. The refusal rule withheld another 31, leaving 259. On JPEGs the corresponding progression was 340 to 293 to 269. Even removing the refusal rule cannot recover the observed gap. [An independent recount](../../../research/visual_evidence/recount.py) checked all 144,326 decisions across seven rules and separated these losses.

All English development passages had been evaluated before. Removing known prior training matches leaves 8,141 English and 1,036 Chinese questions. The balanced changes keep their directions. Among 1,032 Chinese questions with neither measured training nor evaluation overlap, Evidence scored 36.03% and 36.70%, compared with 28.68% and 28.13% for Positive. The overlap check cannot rule out other pretraining exposure. These results apply to development questions with supplied pages under the [length and rendering exclusions](learning.md).

Both fits used a single 4090 D with one host core. [Positive](positive.json) took 92.1 s and [Evidence](evidence.json) 86.0 s through the measured fit. Each peaked at 2,109,888,000 allocated device bytes. Joint [prediction](freeze.json) included 18,570 development and 2,048 retention requests. The original scans, item-level predictions and fitted states remain local.
