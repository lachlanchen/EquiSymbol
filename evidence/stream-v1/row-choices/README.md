# A gain that changed with the control

[Comparison](protocol.md) · [Initialization](initialization.md) · [Kernel check](kernel.json) · [Training](fit.json) · [Matched control](control.json) · [Scores](score.json)

The new loss gave both correct quantities on 19 of 30 Chinese articles. The released reader reached 16. Retraining the original loss from the same initialization as the new loss reached **21**. The extra three articles over the release cannot be attributed to the penalty. The three readers tied on the English articles. The installed reader stays in place.

## Two questions, four possible responses

Given two candidate answers and two questions, the earlier paired loss compares the two permutations. The reader can also give one answer twice. Let $m$ and $n$ be the log odds in favour of the correct answer on the respective questions, summing the mass over every licensed location. The two terms, old and new, are

$$
\log(1+e^{-m-n}) \qquad
\log(1+e^{-m})+\log(1+e^{-n}).
$$

If the correct permutation beats the reverse, either individual question can still be wrong. The correct assignment beats **all three** alternative assignments exactly when both log odds are strictly positive. The [formal proof](../../../research/formal/RowChoices.lean) concerns the two candidate answer sets. At prediction time there are also other intervals and a refusal. Both fits retain the original negative log likelihood over the full domain, with the paired term weighted by 0.25.

## What the reader returned

Each language contributed 30 earlier development articles, each with two questions and a matched edit of the quantities. Exact counts whole answers after the registered normalization. Both requires both originals correct. Four requires the right digit strings in both questions before and after the edit. Caption counts a separate set of 10 questions about a [published technical figure](../paper-caption/). Its repeated views are dependent.

| Language | Reader | Exact / 60 | Both / 30 | Four / 30 | Print / 256 | Typed / 256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Released | 53 | 25 | 24 | 202 | 206 |
| English | Control | 53 | 25 | 24 | 199 | 202 |
| English | Independent | 53 | 25 | 24 | 198 | 201 |
| Chinese | Released | 44 | 16 | 23 | 164 | 166 |
| Chinese | Control | 49 | 21 | 26 | 164 | 167 |
| Chinese | Independent | 46 | 19 | 25 | 165 | 165 |

For the Chinese primary endpoint Independent gained three and lost none against Released, a difference of 10.0 percentage points (95% interval 0 to 23.3). Against Control it gained none and lost two, a difference of −6.7 points (−16.7 to 0). No English article changed joint status. We resampled whole articles in 10,000 paired draws. Neither comparison cleared the prespecified positive lower bound.

The last two columns refer to the larger earlier reading panel, each question supplied once in print and once as text. Losses remained inside two percentage points in both languages. Substituting the next article left zero exact matches in every group. Substituting the companion question left three in English for each model and zero, one and one respectively in Chinese. Caption accuracy was 5, 9 and 5 respectively. We disabled the old calibration for both new readers. Exact answers on these repeated examples do not establish generalization to unseen documents.

## Reproduction

The [first attempt](initialization.md) stopped before updates because the initial tensor checksum differed from the historical digest. The archived initial tensors were unavailable. We saved [one new starting state](initial.json), verified its 3,145,728 discrete assignments against the released reader and restored it twice. Each fit updated 21,739,748 floating parameters in 15,480 steps on the same four passes over 116,140 questions with 39,716 pairs. The control used 437.2 seconds and the new loss used 434.0 seconds on one RTX 4090 D. Peak tensor allocation was 4.22 GiB each. Board consumption was 128.2 and 127.3 kJ respectively. These figures exclude initialization and export.

The [transfer check](transfer.json) covered 750 quantity and caption calls. All 250 released responses were byte-identical to the saved pairs. The [new](reading.json) and [control](reread.json) browser replays used 1,536 calls each. The scorer reopened 4,608 ordinary paired outputs including the release, checking both layers. The private inputs, outputs and experimental checkpoints remain local. One initialization cannot characterize training variability.
