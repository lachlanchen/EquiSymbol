# From the picture of a problem to a written calculation

Writing equations raised the number of correct answers on printed GSM-Symbolic problems from **69 to 258 out of 400** relative to giving just the number. The equations exposed a second problem. Of the 368 strips with internally consistent arithmetic, 111 missed the required stopped answer.

[Comparison](protocol.md) · [Training](training.md) · [Characters](coverage.md) · [Scoring](scoring.md) · [Reconstruction](transport.md) · [Proof](procedure.md)

## The same problems with two answer formats

The two writers began with the [same projected body](../answer-runs/). One learned to return a number. The other learned to write equations before the number. The output at every step was an ordinary visible run of marks or a stop decision. The next step used the written marks. The reader received a paragraph as typed glyphs or as the proposed glyphs of a printed picture. The original crops stayed available for inspection. No original text accompanied the picture. The model saw neither answer choices nor a calculator.

We screened the 7,473 original [GSM8K](https://github.com/openai/grade-school-math) training questions for missing annotations, unsupported characters, width and direct matches with the evaluation questions. We retained **7,372** for both courses. Each saw 22,116 examples including repetitions. The same shuffled examples, padded widths and initial state gave 1,674 updates over three passes per course. Each added 1,474,560 trainable parameters at rank eight to the upper 18 layers. We supervised 73,125 decisions for Number and 820,971 for Work. Training time and target exposure differ. Only the final states were evaluated.

## Completed replies

The main panel took four instances apiece of 100 [GSM-Symbolic](https://arxiv.org/abs/2410.05229) templates. These are controlled changes to human-written problems. The two [MGSM](https://arxiv.org/abs/2210.03057) panels repeat the same 250 questions in English and Chinese. Eighteen English originals overlap between collections. Earlier project work used MGSM and the underlying benchmark families. Original pretraining exposure is unknown. Pictures are machine printings.

Typed gives exact answers from the typed input. The next six columns are for images. End means a nonempty stopped reply. Limit counts capped replies. Form counts grammatical replies without requiring a stop. Last gives a correct final numeral with a stop regardless of the earlier text. Exact requires the requested syntax, a stop and the right answer. Sound additionally requires true equalities and agreement with the final field. Both requires Exact from both input types. Denominators are 400 or 250 as above.

| Panel | Writer | Typed | End | Limit | Form | Last | Exact | Sound | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM-Symbolic | Initial number | 1 | 86 | 314 | 2 | 77 | 1 | — | 1 |
| GSM-Symbolic | Initial work | 6 | 392 | 8 | 10 | 113 | 7 | 6 | 6 |
| GSM-Symbolic | Fitted number | 72 | 400 | 0 | 400 | 69 | 69 | — | 69 |
| GSM-Symbolic | Fitted work | 264 | 399 | 1 | 396 | 258 | 258 | 257 | 257 |
| MGSM English | Initial number | 1 | 66 | 184 | 8 | 58 | 1 | — | 1 |
| MGSM English | Initial work | 9 | 247 | 3 | 16 | 115 | 9 | 9 | 9 |
| MGSM English | Fitted number | 89 | 250 | 0 | 250 | 89 | 89 | — | 89 |
| MGSM English | Fitted work | 174 | 248 | 2 | 247 | 174 | 174 | 171 | 174 |
| MGSM Chinese | Initial number | 2 | 137 | 113 | 17 | 110 | 3 | — | 2 |
| MGSM Chinese | Initial work | 13 | 245 | 5 | 20 | 97 | 12 | 11 | 9 |
| MGSM Chinese | Fitted number | 69 | 250 | 0 | 250 | 71 | 71 | — | 65 |
| MGSM Chinese | Fitted work | 158 | 246 | 4 | 246 | 157 | 157 | 153 | 151 |

All 900 images were readable by the automatic camera. On the primary panel the trained equation writer gave 264 correct typed answers and 258 pictured answers, with 257 correct on both. The camera left 36 marks without an assigned code in 26 pictured questions. Every printed numerical value survived. The [font fallback](coverage.md) drew 39 Turkish lira signs in 15 GSM-Symbolic images. The four conditions in table order scored 0, 0, 0 and 9 of these 15. In 388 questions the right answer did not occur in the text as a numeral. Work recovered it in 251.

### Changing the numbers

How many of the 100 problem families receive correct replies on **every** variant? Both requires all eight answers. Varied restricts the image test to families with at least two distinct reference values. All 100 qualified.

| Writer | Typed | Image | Both | Varied |
| --- | ---: | ---: | ---: | ---: |
| Initial number | 0 | 0 | 0 | 0 |
| Initial work | 0 | 0 | 0 | 0 |
| Fitted number | 5 | 5 | 5 | 5 |
| Fitted work | 54 | 52 | 52 | 52 |

### Paired differences

Percentage points with two-sided 95% percentile intervals. We resampled entire families in the first comparison and problems in each translation panel, using 10,000 draws with PCG64 seed 30270511. Gains and losses count families whose fraction correct on images improved or fell. These are paired, per-contrast intervals. Only the two planned image contrasts and the published application conditions guide the decision.

| Panel | Writers | Typed | Image | Both | More / less |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM-Symbolic | Initial work − Initial number | +1.25 [0.00, +2.75] | +1.50 [0.00, +3.25] | +1.25 [0.00, +2.75] | 5 / 1 |
| GSM-Symbolic | Fitted number − Initial number | +17.75 [+12.25, +23.75] | +17.00 [+11.50, +23.00] | +17.00 [+11.50, +23.00] | 32 / 0 |
| GSM-Symbolic | Fitted work − Initial number | +65.75 [+57.50, +73.75] | +64.25 [+56.00, +72.50] | +64.00 [+55.75, +72.00] | 77 / 0 |
| GSM-Symbolic | Fitted work − Initial work | +64.50 [+56.25, +72.50] | +62.75 [+54.25, +70.75] | +62.75 [+54.25, +71.00] | 77 / 1 |
| GSM-Symbolic | Fitted work − Fitted number | +48.00 [+39.25, +56.50] | +47.25 [+38.75, +55.75] | +47.00 [+38.50, +55.50] | 67 / 3 |
| MGSM English | Initial work − Initial number | +3.20 [+0.80, +5.60] | +3.20 [+0.80, +5.60] | +3.20 [+0.80, +5.60] | 9 / 1 |
| MGSM English | Fitted number − Initial number | +35.20 [+29.60, +41.20] | +35.20 [+29.60, +41.20] | +35.20 [+29.60, +41.20] | 88 / 0 |
| MGSM English | Fitted work − Initial number | +69.20 [+63.60, +74.80] | +69.20 [+63.60, +74.80] | +69.20 [+63.60, +74.80] | 173 / 0 |
| MGSM English | Fitted work − Initial work | +66.00 [+60.00, +72.00] | +66.00 [+60.00, +72.00] | +66.00 [+60.00, +72.00] | 165 / 0 |
| MGSM English | Fitted work − Fitted number | +34.00 [+26.80, +41.20] | +34.00 [+26.80, +41.20] | +34.00 [+26.80, +41.20] | 99 / 14 |
| MGSM Chinese | Initial work − Initial number | +4.40 [+1.60, +7.60] | +3.60 [+0.80, +6.80] | +2.80 [+0.40, +5.60] | 12 / 3 |
| MGSM Chinese | Fitted number − Initial number | +26.80 [+21.60, +32.40] | +27.20 [+22.00, +32.80] | +25.20 [+20.00, +30.80] | 68 / 0 |
| MGSM Chinese | Fitted work − Initial number | +62.40 [+56.40, +68.40] | +61.60 [+55.60, +67.60] | +59.60 [+53.20, +65.60] | 154 / 0 |
| MGSM Chinese | Fitted work − Initial work | +58.00 [+51.60, +64.40] | +58.00 [+51.60, +64.40] | +56.80 [+50.40, +63.20] | 147 / 2 |
| MGSM Chinese | Fitted work − Fitted number | +35.60 [+28.80, +42.40] | +34.40 [+27.60, +41.20] | +34.40 [+27.60, +41.20] | 97 / 11 |

The increase over the trained Number writer on images was **47.25 percentage points** [38.75, 55.75]. The difference persisted on the two reused languages. The Work course supplied over eleven times as many answer decisions, and its answers took longer to generate. This comparison cannot separate the effect of those additional targets from the effect of writing the intermediate steps at test time.

### Reading the quantities

These are exact pictured answers over the requests in each stratum. New value means the answer is absent from all printed decimal literals in the original question. The last three columns partition the panel by conservation of the full list of printed numbers and by absence of printed numbers. This test does not evaluate quantities written in words. A string comparison alone cannot identify the reason for a wrong answer.

| Panel | Writer | New value | List retained | List changed | No numerals |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM-Symbolic | Initial number | 0/388 | 1/398 | 0/0 | 0/2 |
| GSM-Symbolic | Initial work | 7/388 | 7/398 | 0/0 | 0/2 |
| GSM-Symbolic | Fitted number | 64/388 | 69/398 | 0/0 | 0/2 |
| GSM-Symbolic | Fitted work | 251/388 | 258/398 | 0/0 | 0/2 |
| MGSM English | Initial number | 1/235 | 0/245 | 0/0 | 1/5 |
| MGSM English | Initial work | 8/235 | 9/245 | 0/0 | 0/5 |
| MGSM English | Fitted number | 85/235 | 88/245 | 0/0 | 1/5 |
| MGSM English | Fitted work | 163/235 | 172/245 | 0/0 | 2/5 |
| MGSM Chinese | Initial number | 3/234 | 2/246 | 0/0 | 1/4 |
| MGSM Chinese | Initial work | 11/234 | 12/246 | 0/0 | 0/4 |
| MGSM Chinese | Fitted number | 68/234 | 70/246 | 0/0 | 1/4 |
| MGSM Chinese | Fitted work | 148/234 | 154/246 | 0/0 | 3/4 |

## What can we recover from the written steps?

We withheld each variant in turn and tried to reconstruct a common procedure from the other three strips. The audit uses only these three printed calculations and the list of input quantities each question gives the model. It enumerates compatible input positions, earlier results and constants at every operand. A calculation is recoverable only when the three examples show varied correct local arithmetic with the same operation trees and **all** compatible choices give an identical, defined calculation on the fourth input. The held reply and publisher label enter only afterwards. This is a separate diagnostic. No reconstructed value goes back to the writer.

Each row contains 400 withheld positions. Correct checks the recovered result against the benchmark. Same final and Same record require agreement with the held model's locally valid calculation. Joint additionally requires the right benchmark value. Groups counts families with four joint successes.

| Writer | View | Recovered | Correct | Same final | Same record | Joint | Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial work | Typed | 0 | 0 | 0 | 0 | 0 | 0 |
| Initial work | Image | 0 | 0 | 0 | 0 | 0 | 0 |
| Fitted work | Typed | 92 | 85 | 88 | 85 | 81 | 16 |
| Fitted work | Image | 85 | 78 | 79 | 75 | 71 | 14 |

First failed requirement for each unsuccessful reconstruction. Missing and Width refer to input availability and a common number of visible quantities. Calculation means at least one of the three examples lacks a complete, locally valid calculation. Form requires the same operation trees. Constant means there was no variation in the three computed answers. No origin means no input, previous result or fixed literal could supply an operand. Ambiguous and Undefined refer to the held input. These four trials per family overlap.

| Writer | View | Missing | Width | Calculation | Form | Constant | No origin | Ambiguous | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial work | Typed | 0 | 72 | 328 | 0 | 0 | 0 | 0 | 0 |
| Initial work | Image | 0 | 72 | 328 | 0 | 0 | 0 | 0 | 0 |
| Fitted work | Typed | 0 | 72 | 60 | 114 | 1 | 51 | 10 | 0 |
| Fitted work | Image | 0 | 72 | 63 | 113 | 1 | 57 | 9 | 0 |

On pictures, three examples gave a unique way to reconstruct a fourth calculation 85 times. The model itself wrote the same complete record in 75 cases, of which 71 also answered the question correctly. Only 14 of 100 families sustained that agreement and accuracy on all four pictures. Identical numerical procedures can still express a mistaken interpretation.

## Checks and resource use

All 7,200 requests remained in the denominators. The verifier reopened 7,200 issued outputs and 346,987 generated marks, with 0 unissued requests. The separate recount reproduced 102 paired intervals. Each calculation test used exact fractions. [Seven Lean results](procedure.md) cover the local reference test. The checker's input is a completed calculation, so it cannot improve the original answer. Outputs, source questions and individual grades remain private.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [panel](panel.json) | 63.26 | 63.18 | 1.25 | — | — |
| [observe](observe.json) | 372.28 | 48.44 | 1.35 | — | — |
| [course](course.json) | 8.27 | 8.08 | 1.24 | — | — |
| [preflight](preflight.json) | 37.69 | 25.39 | 6.55 | 12.31 | 0.0010 |
| [number](number.json) | 423.88 | 411.44 | 7.28 | 11.17 | 0.0329 |
| [work](work.json) | 443.56 | 431.20 | 4.38 | 12.33 | 0.0345 |
| [emit](emit.json) | 947.74 | 934.50 | 5.76 | 10.14 | 0.0589 |
| [reopen](reopen.json) | 148.03 | 147.91 | 1.42 | — | — |
| [result](result.json) | 1.92 | 1.87 | 1.01 | — | — |
| [check](check.json) | 1.76 | 1.75 | 0.63 | — | — |
| [transport](transport.json) | 1.09 | 1.06 | 0.69 | — | — |

One CPU core per stage. GPU stages occupied a single RTX 4090 D. The memory figures show the observed cgroup peak and PyTorch peak allocation. Energy comes from whole-board counters.

The Work route passed the [application conditions](protocol.md). We keep the full strip visible for checking. Asking for just the number remains a separate option. These estimates apply to short school problems in the tested print faces. The scores give no assurance about arbitrary camera images or the interpretation of unfamiliar problems.
