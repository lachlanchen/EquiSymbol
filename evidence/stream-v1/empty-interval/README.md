# A blank answer among visible intervals

If a question and passage are legible but unrelated, crossing out a part of the photograph cannot test whether the reader knows when to stop. On [DuReader Checklist](https://github.com/baidu/DuReader/tree/master/DuReader-Checklist), 550 of 997 development questions have no answer in the passage. For those questions the right action is to return no ink.

Each request has a fixed-width and a proportional print. The first two counts require success on **both** prints. The last column counts every individual quotation shown, including those from the two copies of the question.

| Reader and rule | Exact when present /447 | Withheld when absent /550 | Balanced accuracy | Correct among issued |
|---|---:|---:|---:|---:|
| [Previous fit](../whole-intervals/) | 95 | 0 | 10.63% | 194/1,993 |
| New fit, always choose | 133 | 0 | 14.88% | 275/1,993 |
| New fit, confidence in the chosen span | 75 | 489 | 52.84% | 156/379 |
| New fit, positive margin over empty | 114 | 441 | 52.84% | 231/778 |
| New fit, calibrated margin over empty | 81 | 504 | 54.88% | 165/433 |

One print failed analysis. It gets no credit for withholding. The equal-weight average of exact-answer and correct-refusal rates rose 2.03 percentage points against the calibrated confidence comparison (paired 95% interval +0.25 to +3.83). Both use the **same** fitted model. Always choosing after the new training improved answerable accuracy by 8.50 points against the previous fit (+4.55 to +12.53). These gains refer to different decisions. The calibrated margin itself lost 3.13 points of answerable accuracy against that previous fit (−6.35 to +0.21). Only 38.1% of its issued quotations were correct. This fails the [requirements for deployment](protocol.md).

## How the choice was learned

Use the two boundary scores at the first contextual position as an extra outcome in the same interval normalization. For a positive, count all admissible occurrences of the given answer together. Train a negative directly on the empty position. See the [derivation](../../../research/formal/EmptyInterval.lean) and [kernel check](proof.json). The reader stores the same 85,836,590 coefficients.

On one RTX 4090 D we trained for 1,725 updates over three passes of 4,600 new prints of 2,300 questions and 4,600 replay prints. The fit took about 70 seconds including setup. Length exclusions removed 153 training, 18 calibration and 50 development requests. Another 17 training requests could not be printed for training. Before reading development labels we fixed one threshold per calibrated rule on 259 separate requests in both prints. We resampled the 988 development document groups together 10,000 times. Earlier studies used this development split. Excluding the 11 cases with earlier training overlap leaves 79/438 and 502/548, or 54.82% balanced accuracy. Earlier pretraining exposure remains unknown.

[Training](course.json) · [Fit](fit.json) · [Locked thresholds](thresholds.json) · [All decisions](result.json) · [Recount](recount.json) · [Source](../../../research/empty_interval/)
