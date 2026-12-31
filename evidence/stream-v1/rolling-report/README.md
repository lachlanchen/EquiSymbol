# What a second calculation can recover

A reader of five short visual questions cut general model calls from 89 to 74 and total request time from 35.30 to 28.57 seconds. It gave four additional correct answers. Just **3 of 29 reports** had every question answered correctly. The original plan requires at least 48 reports and the confidence intervals for improvement include zero. The calculation feature remains experimental.

[Protocol](protocol.md) · [Source selection](panel.json) · [Training](train.json) · [Generation](answers.json) · [Freeze](freeze.json) · [Results](result.json) · [Independent recount](verification.json) · [Code](../../../research/rolling_report/) · [Proofs](../../../research/formal/VisibleOperands.lean)

## The first answer limits the rest

The same local [8B model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) read a page image and the conversation in each condition. The first question received a correct answer on seven reports. A reader could take over once two preceding replies were present. It saw the questions as sequences of image patches. The previous answers entered only at the arithmetic step. Every subsequent question used the actual preceding replies in that condition.

| Method | All correct turns / 89 | Later correct / 60 | Later mean by report | Whole reports / 29 | Writer calls | Seconds | Board kJ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Writer | 26 | 19 | 24.77% | 2 | 89 | 35.30 | 9.46 |
| Read current question | 28 | 21 | 26.78% | 2 | 80 | 31.59 | 8.74 |
| Read up to five questions | 30 | 23 | 28.16% | 3 | 74 | 28.57 | 7.87 |

The five-question gain over the writer averaged 3.39 percentage points for later questions (paired 95% interval 0 to 7.53). Its gain over the current-question ablation was 1.38 points (0 to 4.14). Ten thousand paired resamples used reports as units. Three turns gained credit when a calculation replaced a writer call with the same earlier history. The fourth gain came after earlier replies already differed. No credit was lost. This distinction matters because two systems can both invoke the general writer and give it different inputs.

Five of the 15 calculations were correct. All five used two correct operands. Of the ten failures, **nine would have given the correct value with the original published operands**, keeping the selected operation and positions fixed. This retrospective diagnostic only intervenes at one calculation. It cannot predict how a corrected answer would affect subsequent turns. The current-only predictor answered three of its nine substitutions correctly. Giving that predictor the published operands would have corrected five more.

The [application check](../day/) includes ordinary requests with a single earlier reply. A reader needing two earlier amounts cannot address these errors. The experiment does not change those scores.

## Method and scope

The [ConvFinQA release](https://github.com/czyssrs/ConvFinQA/tree/cf3eed2d5984960bf06bb8145bcea5e80b0222a6) contains 421 development conversations. A shared issuer and year excluded 357, repeated document content excluded 27 and repeated issuer-years excluded eight more. All remaining 29 reports fit on one sheet each. The [renderer](../../../research/rolling_report/data.py) prints original paragraphs and table cells at 16 pixels with no relevant row marked. The writer sees that image and the actual text of each question, with no gold information or OCR. The article and question exclusions are specific to the small reader. The general model's pretraining exposure is unknown. Rate questions can be ambiguous because the benchmark sometimes records a percentage as a displayed number. The single prompt asked for a fraction throughout. There was no rescaling against a reference.

A [222,753-parameter reader](../../../equisymbol/amount_eye.py) classifies 49 actions. One calls the general model. Each of six pairs among the last four replies admits eight oriented calculations. The current-question ablation receives position availability and the current question. The complete reader additionally sees the preceding question glyphs. Each 16 × 16 patch is a reduced visible mark with no trainable symbol ID. A shared projection and dilated convolutions encode local patterns. Ordered position summaries feed a classifier.

We removed duplicate documents or dialogs before partitioning training families. Of 4,749 retained training turns from 532 issuer-years, 1,078 had one matching program, 283 several, and 3,388 none. Training minimizes the negative log of the total probability of the matching actions, assigning the writer action when none match. Each reader received 24 epochs, 912 updates. A match need not recover the intended reasoning. With original earlier amounts on 958 calibration turns from 117 other training families, the full reader answered 240 of 252 attempts correctly at threshold .70. The ablation gave 125 of 131 at .98. These counts cannot be carried over to free conversation.

The [arithmetic kernel](../../../equisymbol/amount_calculation.py) reads complete, single numerical replies and uses rational operations. It declines invalid programs and rounds outputs to five decimal places, nearest with ties to even. A stopped numerical answer earns credit within 0.00001 absolute error. Yes and no require the corresponding answer. The [independent checker](../../../research/rolling_report/check.py) reconstructed every substitution with decimal arithmetic, all 267 decisions, the inherited errors and the three paired intervals.

Both fits together took 100.94 seconds on one RTX 4090 D. Writer restoration took 46.03 seconds, separate from the table. Both small readers restored in 7.4 ms on one CPU. The order rotates across all six permutations. Time includes calls and preparing the glyph response. Board energy covers whole conversation blocks including brief logging. It includes other activity on that board, excludes the CPU, and does not identify the marginal energy of individual answers. Three conversations per page were run once each.

## Why a correct input can still lose credit

Let the visible inputs be $a,b$, with absolute errors bounded by $e,f$, and let $g$ bound the final rounding error. For an intended quotient or relative change, if $|b|>f$, the total error is bounded by

$$
g+\frac{e+|a/b|f}{|b|-f}.
$$

This condition uses the displayed denominator and external error bounds. The denominator may amplify upstream error. Even two correct summands at the grading tolerance can yield an incorrect sum at that same tolerance. The [Lean audit](kernel.json) also covers sums, products, the ratio certificate and pooling of equivalent programs. It gives no guarantee that a question was routed correctly or that an earlier reply was accurate.

The design draws on [ConvFinQA](https://aclanthology.org/2022.emnlp-main.421/), [FinQA](https://aclanthology.org/2021.emnlp-main.300/) and [program-aided generation](https://proceedings.mlr.press/v202/gao23f.html). The operation set is closed. Reports, questions, output packets and fitted states remain local. This experiment provides no assurance for use in financial decisions.
