# When the right answer is already on the page

Two questions can ask for a difference and one of the numbers in it. The earlier reader could often subtract but never got both answers right on the 192 mixed pairs in this comparison. After learning to select quantities within a page, the reader got both right on 121 mixed pairs, 176 pairs asking for two stated values and 135 pairs asking for two calculations. The three groups have equal size by design. Their pooled 432/576 measures this mixture alone.

[Plan](protocol.md) · [Bound in Lean](law.md) · [Prediction and training code](../../../research/return_value/) · [First experiment](../variable-questions/)

## Same ink, different requests

We found 87,998 eligible patterns in 200,488 Ape210K training records. We took 12,288 by fixed hash order. Each passage supplies two uniquely mentioned values in separate clauses. One clause at a time, we substitute a question word for the number in the clause, leaving the original passage intact. Two question words per address give 49,152 derived requests. The label points to the missing value’s position. No masking or clause generation takes place at inference.

The [record of the additional course](course.json) distinguishes published data from derived requests. We trained all 26,678,215 parameters in the original reader. This [fit](cloze.json) includes 162,549 article questions, 68,897 DROP questions and eight passes over 2,510 Chinese arithmetic examples. The new examples also change the training order and cost. The comparison estimates their joint effect. The first preflight stopped because a label array hid the batch labelling method. The [corrected entry point](../../../research/return_value/printed_targets.py) restored that method. The successful [preflight](preflight.json) changed no starting weights. The 15,254 updates took 484.1 seconds on one RTX 4090 D, after loading.

Of 2,150 eligible [UnbiasedMWP](https://aclanthology.org/2022.findings-naacl.104/) passage patterns we excluded the [previous 384](../variable-questions/) and another 12 matching this course. We drew up to 192 new patterns per group without replacement in the original order. There were 293, 605, 856 available in the arithmetic, mixed and direct groups. We kept all selected cases. None contributed to fitting. We know the method's failure on the earlier set. The passages here test different patterns under the published screening rules.

## Two questions, two pictures per request

The question and passage are typeset separately. We retain the published wording. Each pair needs two different values, including in the stated group. Exact grading requires the decimal alone. Support also requires the operation and its values. A copied phrase with the correct digits earns numerical credit but lacks the direct action. Reversed counts two correct answers in opposite order. Same reply counts identical nonempty packets.

| Reader | Both right | Pooled % | Mean of three % | Stated | Supported | Calculated | Supported |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0/576 | 0.00 | 0.00 | 15/576 | 0 | 23/576 | 23 |
| Result | 137/576 | 23.78 | 23.78 | 2/576 | 0 | 449/576 | 449 |
| Calculation | 139/576 | 24.13 | 24.13 | 3/576 | 0 | 451/576 | 451 |
| Cloze | 432/576 | 75.00 | 75.00 | 543/576 | 543 | 448/576 | 448 |

| Pair | Reader | Both right | Both supported | Reversed | Same reply | Questions right |
|---|---|---:|---:|---:|---:|---:|
| Two calculations | Original | 0/192 | 0/192 | 0/192 | 30/192 | 22/384 |
| Two calculations | Result | 137/192 | 137/192 | 0/192 | 6/192 | 319/384 |
| Two calculations | Calculation | 139/192 | 139/192 | 0/192 | 7/192 | 322/384 |
| Two calculations | Cloze | 135/192 | 135/192 | 0/192 | 12/192 | 319/384 |
| Mixed | Original | 0/192 | 0/192 | 0/192 | 11/192 | 7/384 |
| Mixed | Result | 0/192 | 0/192 | 0/192 | 75/192 | 130/384 |
| Mixed | Calculation | 0/192 | 0/192 | 0/192 | 80/192 | 129/384 |
| Mixed | Cloze | 121/192 | 121/192 | 0/192 | 7/192 | 310/384 |
| Two stated | Original | 0/192 | 0/192 | 0/192 | 0/192 | 9/384 |
| Two stated | Result | 0/192 | 0/192 | 0/192 | 110/192 | 2/384 |
| Two stated | Calculation | 0/192 | 0/192 | 0/192 | 99/192 | 3/384 |
| Two stated | Cloze | 176/192 | 176/192 | 1/192 | 1/192 | 362/384 |

For two calculations the new reader gained seven pairs and lost eleven against Calculation. The interval on this difference includes a drop larger than the five-point tolerance on the observed score. We cannot rule out a material regression in arithmetic. For mixed and stated pairs the gains come from a base of zero on each control. Across the two kinds of question, 543 of 576 stated values and 448 of 576 calculated answers were exact. The recorded operation and quantities agree with the annotation for every one of these exact answers.

## Within a passage pattern

| Pair | Reference for Cloze | Gains | Losses | Difference in points | 95% interval |
|---|---|---:|---:|---:|---:|
| Two calculations | Original | 135 | 0 | 70.31 | [63.54, 76.56] |
| Two calculations | Result | 9 | 11 | -1.04 | [-5.73, 3.65] |
| Two calculations | Calculation | 7 | 11 | -2.08 | [-6.25, 2.08] |
| Two calculations | Changed page | 135 | 0 | 70.31 | [63.54, 76.56] |
| Two calculations | Reversed answers | 135 | 0 | 70.31 | [63.54, 76.56] |
| Mixed | Original | 121 | 0 | 63.02 | [56.25, 69.79] |
| Mixed | Result | 121 | 0 | 63.02 | [56.25, 69.79] |
| Mixed | Calculation | 121 | 0 | 63.02 | [56.25, 69.79] |
| Mixed | Changed page | 121 | 0 | 63.02 | [56.25, 69.79] |
| Mixed | Reversed answers | 121 | 0 | 63.02 | [56.25, 69.79] |
| Two stated | Original | 176 | 0 | 91.67 | [87.50, 95.31] |
| Two stated | Result | 176 | 0 | 91.67 | [87.50, 95.31] |
| Two stated | Calculation | 176 | 0 | 91.67 | [87.50, 95.31] |
| Two stated | Changed page | 176 | 0 | 91.67 | [87.50, 95.31] |
| Two stated | Reversed answers | 176 | 1 | 91.15 | [86.46, 95.31] |

Each difference uses both correct as its endpoint. We resampled intact pairs 10,000 times within each group. Changed page uses the next passage in that group with the same questions. Reversed answers counts the exact pair in the wrong order. Intervals are unadjusted and conditional on these weights. They do not account for other training runs or investigation of the earlier errors.

Substituting another passage eliminated every two-answer success. Interchanging the two expected answers on the original passage yielded just one two-answer match. These checks tell us the replies depend on both the page and the question. They do not establish comprehension of an unfamiliar arithmetic operation.

## Same reader, previous questions

| Pictured panel | Questions | Original | Result | Calculation | Cloze |
|---|---:|---:|---:|---:|---:|
| DROP | 383 | 256 | 254 | 256 | 255 |
| English | 256 | 106 | 108 | 109 | 105 |
| Chinese | 248 | 191 | 192 | 192 | 189 |

These are the earlier 887 picture questions. The three fixed controls retain their earlier CPU measurements. The seven Chinese requests about receipt scans below come from an earlier worked example. They motivated the new study and are separate from every test above.

| Request | Expected | Decision | Reply | Stream |
|---|---:|---|---|---|
| [Question 1](../retained-answers/example/zh/q1.png) | 147 | read | [147](worked/54cd32dcb5dd5c6c8aba164c59e3ac2c47cb1917abb9b4c8ad6659afc74b4b30.png) | [EQG](worked/c1b9e00fcbbfbe9d34ceda1bb5cd0525334e5abeca222ce95c56b0a776e0d28c.eqg) |
| [Question 2](../retained-answers/example/zh/q2.png) | 51 | quote | [51个](worked/21073e0daf09d003073542c9202724fde5e513c6782586b71f0f65bd914a680b.png) | [EQG](worked/bdb1a5db00c60dc18627dbedaa89c95634a5c5059844f883b8935f3ddfa2b020.eqg) |
| [Question 3](../retained-answers/example/zh/q3.png) | 109 | read | [109](worked/6da8da143e3673559c18a20f61861cfc5ece24e10880ff7c049b3c29308fb55e.png) | [EQG](worked/d36bd7529c70bed0c98034dd5f27e0524f184a6c9860e008e665d6a20f7ac8a6.eqg) |
| [Question 4](../retained-answers/example/zh/q4.png) | 66 | read | [66](worked/a4394118ddbe9406794662b8eeda72d3cb6ab827b729834ba02e35621e57c584.png) | [EQG](worked/2916cc17580cfcd421a1283f12a866f647cbe03e7957ba07057015bee05ca0c7.eqg) |
| [Question 5](../retained-answers/example/zh/q5.png) | 2019 | decline | — | — |
| [Question 6](../retained-answers/example/zh/q6.png) | 43 | difference | [43](worked/4ed0b08f2a6235827c8b471847eced211be8fb12d2e4ed80caef345fc9bd0212.png) | [EQG](worked/59d09e44ce54d0aa3b3dfdda08b7fc412a32700516b40f2c3ca249587eb5b5f3.eqg) |
| [Question 7](../retained-answers/example/zh/q7.png) | Decline | decline | — | — |

The reader recovered both **109** and **66**, while keeping **43** for their difference. It still supplied an extra unit for 51 and declined the year. On the English version it wrote 38 in place of 109. The saved glyphs preserve the mistakes.

[All 42 worked replies](example.json) cover both languages and the typed, image and reusable glyph inputs. The decimal calculation is executed from the learned selections. The displayed answers come from the recorded PNGs.

## Typed questions and typed passage

| Pair | Reader | Both right | Both supported | Reversed | Same reply | Questions right |
|---|---|---:|---:|---:|---:|---:|
| Two calculations | Original | 0/192 | 0/192 | 0/192 | 36/192 | 12/384 |
| Two calculations | Result | 134/192 | 134/192 | 0/192 | 10/192 | 313/384 |
| Two calculations | Calculation | 137/192 | 137/192 | 0/192 | 9/192 | 317/384 |
| Two calculations | Cloze | 136/192 | 136/192 | 0/192 | 16/192 | 318/384 |
| Mixed | Original | 0/192 | 0/192 | 0/192 | 11/192 | 4/384 |
| Mixed | Result | 0/192 | 0/192 | 0/192 | 76/192 | 122/384 |
| Mixed | Calculation | 0/192 | 0/192 | 0/192 | 86/192 | 131/384 |
| Mixed | Cloze | 125/192 | 125/192 | 0/192 | 4/192 | 314/384 |
| Two stated | Original | 0/192 | 0/192 | 0/192 | 0/192 | 7/384 |
| Two stated | Result | 0/192 | 0/192 | 0/192 | 117/192 | 3/384 |
| Two stated | Calculation | 0/192 | 0/192 | 0/192 | 113/192 | 3/384 |
| Two stated | Cloze | 179/192 | 179/192 | 1/192 | 1/192 | 366/384 |

## Same picture questions with another picture of the passage

| Pair | Reader | Both right | Both supported | Reversed | Same reply | Questions right |
|---|---|---:|---:|---:|---:|---:|
| Two calculations | Original | 0/192 | 0/192 | 0/192 | 0/192 | 0/384 |
| Two calculations | Result | 0/192 | 0/192 | 0/192 | 97/192 | 1/384 |
| Two calculations | Calculation | 0/192 | 0/192 | 0/192 | 79/192 | 1/384 |
| Two calculations | Cloze | 0/192 | 0/192 | 0/192 | 52/192 | 0/384 |
| Mixed | Original | 0/192 | 0/192 | 0/192 | 0/192 | 0/384 |
| Mixed | Result | 0/192 | 0/192 | 0/192 | 108/192 | 1/384 |
| Mixed | Calculation | 0/192 | 0/192 | 0/192 | 92/192 | 1/384 |
| Mixed | Cloze | 0/192 | 0/192 | 0/192 | 105/192 | 1/384 |
| Two stated | Original | 0/192 | 0/192 | 0/192 | 0/192 | 0/384 |
| Two stated | Result | 0/192 | 0/192 | 0/192 | 99/192 | 1/384 |
| Two stated | Calculation | 0/192 | 0/192 | 0/192 | 93/192 | 1/384 |
| Two stated | Cloze | 0/192 | 0/192 | 0/192 | 92/192 | 0/384 |

## Deployment decision

The fitted reader met the numerical and retention requirements on these samples.

The option is limited to short printed passages. Check the selected amounts before using them. The new questions test numerical answers under controlled typography. They do not test camera photographs, reasoning about prices in general or the full range of primary school mathematics. A separate application check is required before use.

The [release](read.json) used one CPU core for 1254.0 seconds of prediction. The [check of returned pictures and choices](freeze.json) preceded the [answer join](result.json). The [recount](check.json) covers 14,753 decisions, including any missing responses, 24,013 archived objects and 15 paired intervals. Raw assessment pages and replies stay local.
