# When should a reader leave a question unanswered?

[Public notices](desk.md) · [Design](protocol.md) · [Architecture](method.md) · [Derivation and Lean proof](decision.md) · [All scores](grade.json) · [Independent recount](recount.json) · [Implementation](../../../equisymbol/quote_or_silence.py)

Suppose a reader can find the time of a lecture. What happens when the same notice omits the name of the speaker? The answer must depend on the question and the page together. We trained a second pass to decide whether to release the actual marks the reader chose. **The decision improved on simpler confidence scoring on Chinese DuReader, lost on English SQuAD, and showed no clear gain across three other Chinese domains.** Automatic withholding remains optional.

## What changed

Deep retains its camera and all 31,165,916 parameters. A branch with 14,641,155 parameters shares the first four blocks, marks a proposed span in the saved representation and predicts a hit, a missed answer or the absence of any answer. For a fixed proposal a miss earns nothing under either action. Under equal class weighting and unit reward for correct answers and correct refusals, choosing to answer depends on the comparison of hit and absence mass. The [proof](../../../research/formal/QuoteOrSilence.lean) concerns true probabilities. Learning and calibrating them is a separate problem.

In an earlier reading course 36,727 of 53,213 positive English questions recurred, against 17 of 27,465 negatives. [All](fit-all.json) sampled the full course. [Separated](fit-separated.json) excluded previously seen questions, leaving 16,486 positive and 27,448 negative English questions. The Chinese pools fell from 1,061 positives and 1,409 negatives to 1,060 and 1,407. Both fitted 131,072 presentations in 4,096 updates from the same initial state. The branches saw 79,087 and 46,401 distinct examples respectively, so separation also changes repetition. Elapsed times were 112.5 and 113.5 seconds on one RTX 4090 D. Peak allocations were 5.50 and 5.49 GB. Whole-board counter differences were 32.08 and 32.43 kJ.

## Where the shared threshold fails

The [calibration set](calibration.json) supplies 89 correctly located English answers and 33 Chinese ones. The registered ranks set the English cutoff at −1.678 and the Chinese cutoff at −5.518 on the log odds of hit against absence. Protecting both groups with the smaller cutoff admits many weak English answers. The policy sees no collection or language ID. These are results on the original uncut question and passage images, including optical errors.

| Evaluation | Positive / negative | Located before check | Located after | Correct refusals | Decision score | Change vs confidence in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD clean | 4,058 / 4,180 | 3,054 | 3,054 | 95 | 38.77% | −4.71 [−5.87, −3.60] |
| SQuAD JPEG | 4,058 / 4,180 | 3,081 | 3,081 | 118 | 39.37% | −4.55 [−5.67, −3.50] |
| DuReader clean | 460 / 587 | 116 | 111 | 385 | 44.86% | +20.01 [17.70, 22.26] |
| DuReader JPEG | 460 / 587 | 114 | 109 | 375 | 43.79% | +19.24 [16.90, 21.53] |
| M2QA clean | 2,676 / 1,784 | 924 | 836 | 680 | 34.68% | −1.47 [−3.03, 0.08] |

The score averages location accuracy on answerable questions and correct refusal rate on unanswerable ones. Confidence uses the original probability of the chosen interval. Paired percentile intervals use 10,000 resamples of articles for SQuAD and DuReader and passages within domains for M2QA. SQuAD has only 35 article clusters. On 3,644 English pairs on a shared paragraph the reader got both decisions right 55 and 64 times across the two prints, below confidence at 288 and 295. DuReader had only three such pairs. The M2QA counts were 188 against 205 out of 1,784. Separate answerable checks retained 342 of 342 and 363 of 363 located English answers and 187 of 204 and 185 of 203 Chinese answers.

Removing prior question exposure helped against All by 1.14 [0.76, 1.55] and 1.40 [0.82, 2.05] points in English. These gains cannot rescue the primary comparison. Using the separately calibrated probability of any answer kept 2,943 clean English hits and refused 1,856 unsupported requests. Equal costs without the protective threshold kept only 2,334 hits and declined 3,421. These secondary controls expose a tradeoff. Neither replaces the primary choice after seeing the scores.

## Transfer and prior use

[Source selection](source.json) retained all questions on 295 creative, 300 news and 296 review passages from the Chinese M2QA development release. The printer excluded 25 creative and 15 review questions. We kept the original line breaks. The earlier experiments used overlapping passage and question sets. Exposure in backbone pretraining is unknown.

| Domain | Exact regions | Correct refusals | Score | Confidence |
| --- | ---: | ---: | ---: | ---: |
| Creative writing | 276 / 885 | 215 / 590 | 33.81% | 37.77% |
| News | 358 / 900 | 191 / 600 | 35.81% | 38.58% |
| Reviews | 202 / 891 | 274 / 594 | 34.40% | 32.07% |

On the 748 questions without prior passage or question matches the reader found 137 of 444 answer locations and refused 126 of 304 unsupported questions. Its score was 36.15%. After the previous comparison screen 1,032 DuReader questions remain and no SQuAD question remains. The development populations above test a change prompted by earlier results.

## Warm single requests on a 4090 D

Each row covers 64 passages with a positive and a negative question each. The same clean pixels went to the reader and Qwen3-VL-8B-Instruct. On this panel a hit requires the exact **spelling**. Both arms had to answer without alternatives. The clock covers each single request separately. Time runs through answer materialisation. The compact reader also returns source glyphs. This comparison cannot tell whether the larger model could point to an exact location.

| Questions | Compact hits / refusals | 8B hits / refusals | Compact seconds | 8B seconds | Time ratio, 95% interval | Score difference in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English SQuAD | 47 / 1 | 33 / 33 | 1.191 | 125.218 | 105.18 [96.02, 116.14] | −14.06 [−22.66, −4.69] |
| Chinese M2QA | 27 / 27 | 23 / 21 | 1.077 | 125.074 | 116.17 [106.08, 128.38] | +7.81 [−2.34, 17.97] |

The Chinese subset alone meets the prespecified speed and five-point quality margins. Removing the two capped Chinese generations gives a time ratio of 111.82 [101.40, 124.09]. There were no English caps. The English test misses both requirements. The reader's Chinese balanced spelling score was 42.19% against 34.38% for the 8B model. Both still make frequent mistakes. A hundredfold advantage at comparable quality **did not hold across languages**.

The [sealed runs](seal.json) comprise [25,078 compact observations](emit-compact.json), [256 repeated requests through the serving path](emit-reader.json) and [256 generator outputs](emit-general.json). All repeated proposals, actions and scores agree. The second calculation reproduced 175,546 decisions and 471 intervals. Clock comparisons include optical input handling, with setup reported separately. The compact model took 2.85 seconds to restore and 2.97 to warm up. The corresponding times were 13.31 and 3.34 seconds for the 8B model. The raw questions, source material and individual replies remain local.

## Try the optional decision

On [the four authored notices](desk.md), all six input routes preserved the eight correct locations and withheld just one of four unsupported answers. For instance the reader accepted “binary stars” as the lecturer. On the pictured page it returned the correct original marks for Room 207 but spelled the zero as O. The [72 checked decisions](decisions.json) bind the original files. These are demonstrations.

With the local weight directory and the verified Deep installation, add the decision branch as follows.

```bash
python -m equisymbol.read_quote \
  --check "$HOME/.cache/equisymbol/quote-or-silence/models/calibration.json" \
  --sha256 04fb00a4d7909710669b3563b6bccbcc4b470eac9c8005b70dd2cfe6ab94edb3 \
  --image evidence/stream-v1/quote-or-silence/desk/notice/page.png \
  --question-text 'Who will give the lecture?' --out lecturer
```

The candidate is a diagnostic branch. The standard reader keeps its earlier behaviour.
