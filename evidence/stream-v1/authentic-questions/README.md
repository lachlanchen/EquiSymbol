# Does learning from authentic search questions recover more answers?

The continuation found four more exact answers on 128 pictured questions with an answer. On the 128 questions without one, it gave up 28 correct refusals. The average of these two rates fell from 59.4% to 50.0%. The earlier reader remains the default.

[Plan](protocol.md) · [Selection](course.json) · [Camera](camera.json) · [Training](fit.json) · [Replies](outputs.json) · [Reopening](verification.json) · [Accuracy](score.json) · [Recount](audit.json)

## Where the supervision came from

The first update sometimes stopped on a page that contained the answer. The added examples pair questions from Chinese search with literal answers. They teach where to begin a reply. Every new example has an answer, whereas the rehearsal material also asks the model to decline when the source provides none. This difference in supervision matters when the model decides whether to answer at all.

Of 14,520 questions in the [DuReader Robust](https://aclanthology.org/2021.acl-short.120/) training release, 12,288 provided new literal answers. The filters removed 99 overlength examples, two without a usable answer, 42 without a writable reference, 217 matching a 47-character passage, 118 matching a title and four matching a field. The selection cap left 1,750 more unused. Rehearsal came from the original training set.

| Group | Rehearsed | Answerable | Unsupported |
|---|---:|---:|---:|
| checklist | 2467 | 1065 | 1402 |
| cmrc | 3072 | 3072 | 0 |
| english | 3072 | 2082 | 990 |
| paired | 3072 | 2247 | 825 |
| translated | 3072 | 2079 | 993 |

The resulting 27,043 examples contained 22,833 positive questions and 4,210 negatives. The same rank-eight update to the upper 18 attention layers received one more pass. We began from the terminal [first reader](../answer-runs/fit.json) and reset AdamW, with a cosine schedule and peak learning rate 0.00002. The cap was 2,048 padded positions per step. The original 1,135 calibration examples were excluded from gradient updates. This comparison changes the data mixture and adds optimization. It cannot isolate the effect of either one alone.

## Two separate sets of Chinese questions

The second selection came from Checklist development. We removed the first 256 cases and matching articles, questions, complete passages and long normalized matches. We also checked the training courses and required distinct groups. The original camera processed both inputs as pictures. Both reading updates were allowed to use the [extended writing alphabet](../full-script/). No answer was shown to the writer. A reply had to remain on its own page. The writer could decline before writing a mark.

Each arrow compares counts before and after continuation. Refused counts correct refusals on unsupported questions. Missed by refusal counts premature stops on positive questions. Changed counts different output, location or stop records. F1 averages over positives, assigning zero to a missing reply. Exchanged museum pictures keep the original answer keys to diagnose ungrounded guesses.

| Setting | Positive | Negative | Exact | Refused | Missed by refusal | F1 | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Second Checklist | 128 | 128 | 37 → 41 | 115 → 87 | 41 → 21 | 0.450 → 0.537 | 79 |
| Previous Checklist | 128 | 128 | 28 → 43 | 118 → 93 | 43 → 29 | 0.424 → 0.530 | 72 |
| English mixed | 128 | 128 | 102 → 100 | 108 → 108 | 11 → 14 | 0.853 → 0.829 | 24 |
| Chinese mixed | 128 | 128 | 66 → 67 | 104 → 103 | 14 → 14 | 0.733 → 0.730 | 29 |
| English | 256 | 0 | 216 → 206 | — | 17 → 23 | 0.897 → 0.868 | 27 |
| Simplified Chinese | 256 | 0 | 173 → 182 | — | 5 → 2 | 0.896 → 0.917 | 43 |
| Traditional Chinese | 246 | 0 | 182 → 194 | — | 10 → 3 | 0.895 → 0.927 | 26 |
| Chinese question on English | 96 | 0 | 61 → 59 | — | 12 → 16 | 0.764 → 0.737 | 17 |
| English at an angle | 96 | 0 | 80 → 75 | — | 7 → 10 | 0.892 → 0.855 | 11 |
| Chinese at an angle | 96 | 0 | 65 → 67 | — | 0 → 0 | 0.892 → 0.920 | 18 |
| Museum | 48 | 0 | 43 → 43 | — | 0 → 0 | 0.977 → 0.977 | 15 |
| Exchanged museum | 48 | 0 | 0 → 0 | — | 47 → 41 | 0.000 → 0.076 | 8 |

On the second selection, the extra 48 replies divide into 20 on answerable examples and 28 on unsupported ones. Seven previously wrong positives became exact and three earlier hits were lost. The previous selection had a larger positive gain of 15. Both sets lost correct refusals. The difference across selections cautions against predicting the positive gain from the first set alone.

## Paired evidence

The positive measure is exact agreement, the negative measure is the correct refusal rate and balanced is their mean. Changes and percentile limits use percentage points and 10,000 paired draws of source groups per setting. Gains and losses count the individual reversals. The first three rows cover the second selection.

| Setting | Endpoint | Gains / losses | Change | Lower | Upper |
|---|---|---:|---:|---:|---:|
| Second Checklist | positive | 7 / 3 | 3.13 | -1.63 | 8.06 |
| Second Checklist | negative | 0 / 28 | -21.88 | -29.17 | -14.96 |
| Second Checklist | balanced | — | -9.38 | -13.79 | -5.11 |
| Previous Checklist | positive | 15 / 0 | 11.72 | 6.35 | 17.65 |
| Previous Checklist | negative | 1 / 26 | -19.53 | -27.01 | -12.31 |
| Previous Checklist | balanced | — | -3.91 | -8.51 | 0.65 |
| English mixed | positive | 3 / 5 | -1.56 | -6.06 | 2.44 |
| English mixed | negative | 2 / 2 | 0.00 | -3.08 | 3.20 |
| English mixed | balanced | — | -0.78 | -3.15 | 1.60 |
| Chinese mixed | positive | 7 / 6 | 0.78 | -4.84 | 6.92 |
| Chinese mixed | negative | 3 / 4 | -0.78 | -4.76 | 3.15 |
| Chinese mixed | balanced | — | 0.00 | -3.69 | 3.82 |

The interval for the primary gain crosses zero and the upper limit for the balanced change is negative. The candidate also lost more than three points on upright and inclined English pages and replied on seven wrong museum pictures where the first update replied on one. The 12 extra hits in Traditional Chinese did not meet the conditions for exchanging the reader.

## Resources and scope

Seconds cover one serial worker per stage. GPU columns give peak allocated memory and the measured whole-board energy on an RTX 4090 D. The same model handles all reading cases, with one adapter active at a time. Reused inputs and control outputs retain their original preparation costs.

| Stage | Seconds | GiB | kWh |
|---|---:|---:|---:|
| course | 100.4 | — | — |
| camera | 260.4 | — | — |
| fit | 930.7 | 11.82 | 0.0756 |
| outputs | 512.4 | 10.28 | 0.0245 |
| verification | 159.5 | — | — |
| score | 0.9 | — | — |
| audit | 1.5 | — | — |

The update took 3,876 steps in 856.3 seconds. Mean calibration loss rose from 0.23457 to 0.26027 nats per supplied decision, across all 6,723 positions. The verification pass reopened all 2,422 newly recorded responses. Each of the 1,702 nonempty returns could be traced to its cited strip, including wrong answers. Independent counting from the saved files reproduced the estimates and endpoints of all 20 intervals within 10⁻¹⁶.

This is a separate selection from a development collection also used historically. Earlier exposure of the pretrained body is unknown. Reference text, web passages, responses and trained changes remain local. The public record contains source and file hashes and aggregate measurements.
