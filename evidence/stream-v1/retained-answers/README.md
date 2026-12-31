# Answering when the page says enough

The reader recovered all 41 earlier English quotations while refusing nine more questions that lacked a supported answer. In a separate test of two accounts per film, it answered and declined correctly on 7 of 68 picture pairs. The original reader succeeded on 6. The new setting is available on the training workstation for checking an individual page.

[Use the reader](../../../docs/glyphs.md) · [Commands](../../../docs/glyphs-cli.md) · [Protocol](protocol.md) · [Model and proof](law.md) · [Earlier rule](../paired-refusal/)

## What is at stake

The same system has to return an answer when the page supports it and leave the other question unanswered. Ranking cutoffs by success on both questions favours decisions that can cost individual correct answers. We constrained that cost on the same 4,195 reserved training observations. The [Page model](../answer-address/) keeps its 26,678,215 reader parameters. The region camera, glyph vocabulary and other fixed resources are additional. We trained the reader on 231,446 real questions for two passes. Only the cutoffs change in this trial. The rule learns two cutoffs for log odds, selected by the model's own language decision.

On each passage with at least one previously correct answer, measure the fraction withdrawn. Allow a change in how often these passages occur, up to twice the original weight on each. The highest possible average fraction withdrawn must remain at or below 10%. It suffices to place as much weight as allowed on the largest losses first. An independent calculation used the sharp bound given in the [proof](law.md).

| Language | Rows | Passages | Correct | Lost | Paired worst | New worst | Feasible / cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 2,637 | 217 | 395 | 15 | 37.96% | 9.38% | 182 / 1,895 |
| Chinese | 1,558 | 321 | 711 | 21 | 7.84% | 7.84% | 58 / 1,190 |

The passage and correct counts refer to the protected set. The two worst cases compare the earlier paired rule and this constrained fit on that set. Lost counts individual answers withdrawn by the constrained fit. The guarantee concerns calibration passages under these changes in frequency. Its transfer is an empirical question.

## Earlier development questions

| Input | Pairs or questions | Page accepted | Retained accepted | Page refusals | Retained refusals | Page joint | Retained joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | 128 | 41 | 41 | 56 | 65 | 18 | 22 |
| CJRC | 124 | 85 | 83 | 104 | 108 | 71 | 72 |
| DROP text | 9536 | 6552 | 6552 | — | — | — | — |
| DROP pictures | 383 | 256 | 256 | — | — | — | — |

Accepted counts correct replies on supported questions. Refusals count correct decisions on unsupported questions. Joint counts passages with both right. In DROP each question has a numerical answer and we count only exact answers. The pictured checks include changes of passage. The [decision](result.json) and [recount](verification.json) apply the original thirteen criteria to 11,310 observations.

In English, 22 of 128 passages had both answers right, up from 18 with Page. In Chinese the figure rose from 71 to 72 of 124. Chinese quotations fell from 85 to 83 while correct refusals rose from 104 to 108. The numerical checks passed all thirteen requirements, including retention on the earlier questions. These observations informed the design. The [original cutoff trial](../paired-refusal/) is preserved, along with the [browser comparison](application.json) of this installation.

## A question about two accounts of one film

We used the two test files from [DuoRC](https://aclanthology.org/P18-1156/), at the registered [revision](https://github.com/duorc/duorc/tree/f8520942ea5e98e135e1eae0f6851db86d3407d9/dataset). Each question has a labelled answer in exactly one account and an explicit unanswerable label in the other. The reader sees one pair of inputs at a time. Answer, Refuse and Both count correct replies on the supporting account, refusals on the other account and complete successes on the same question. Either pools both directions. A pair with a failed input remains in the denominator. A double refusal earns no credit for the pair. The paired intervals use 10,000 draws of whole films. Fewer than 24 films give counts only.

| Input | Supported by | Films | Questions | Rule | Answer | Refuse | Both | Both declined | Failures | Change from Page, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Images | Either | 43 | 68 | Page | 21 | 17 | 6 | 1 | 2 | — |
| Images | Either | 43 | 68 | Paired | 21 | 34 | 10 | 8 | 2 | 5.88 [1.41, 11.94] |
| Images | Either | 43 | 68 | Retained | 21 | 21 | 7 | 2 | 2 | 1.47 [0.00, 4.62] |
| Images | SelfRC | 41 | 61 | Page | 21 | 17 | 6 | 1 | 2 | — |
| Images | SelfRC | 41 | 61 | Paired | 21 | 33 | 10 | 7 | 2 | 6.56 [1.56, 13.11] |
| Images | SelfRC | 41 | 61 | Retained | 21 | 21 | 7 | 2 | 2 | 1.64 [0.00, 5.17] |
| Images | ParaphraseRC | 5 | 7 | Page | 0 | 0 | 0 | 0 | 0 | — |
| Images | ParaphraseRC | 5 | 7 | Paired | 0 | 1 | 0 | 1 | 0 | — |
| Images | ParaphraseRC | 5 | 7 | Retained | 0 | 0 | 0 | 0 | 0 | — |
| Type | Either | 43 | 68 | Page | 30 | 16 | 9 | 1 | 0 | — |
| Type | Either | 43 | 68 | Paired | 29 | 30 | 16 | 4 | 0 | 10.29 [2.99, 18.92] |
| Type | Either | 43 | 68 | Retained | 30 | 21 | 10 | 1 | 0 | 1.47 [0.00, 4.62] |
| Type | SelfRC | 41 | 61 | Page | 29 | 16 | 9 | 1 | 0 | — |
| Type | SelfRC | 41 | 61 | Paired | 28 | 29 | 16 | 3 | 0 | 11.48 [3.33, 21.31] |
| Type | SelfRC | 41 | 61 | Retained | 29 | 21 | 10 | 1 | 0 | 1.64 [0.00, 5.08] |
| Type | ParaphraseRC | 5 | 7 | Page | 1 | 0 | 0 | 0 | 0 | — |
| Type | ParaphraseRC | 5 | 7 | Paired | 1 | 1 | 0 | 1 | 0 | — |
| Type | ParaphraseRC | 5 | 7 | Retained | 1 | 0 | 0 | 0 | 0 | — |

All 68 questions from 43 films were read against each account with type and pictures, giving 272 input pairs. On the pictured comparisons, the constrained rule kept 21 correct replies and raised correct refusals from 17 to 21. One additional question earned both credits. The increase of 1.47 percentage points had a 95% interval of 0.00 to 4.62, which misses the requirement for a positive lower limit. The seven questions supported in ParaphraseRC alone are especially difficult. None earned both credits.

The previous, less restrictive fit scored **10** complete picture pairs and **16** typed pairs. Its advantage over Page on pictures was 5.88 points [1.41, 11.94]. It also declined both accounts on eight pictured questions, against two with the new fit. A limit that protected answers on development passages did not maximize joint success on these films. The earlier fit remains outside the application. On 34 of 68 questions no answer alternative occurred literally in either plot, while 13 had a literal match in both. These are case-sensitive substring checks after normalizing whitespace and canonically equivalent characters. They show why finding a string and interpreting an account are distinct tasks.

This is a test of using an account to decide whether to answer. A passage can imply the answer indirectly or disagree with another source. The primary test uses pictures of the accounts and questions. We froze the deployed rule before opening this test. No movie plot or reply is redistributed.

[Selection](survey.json) · [Native outputs and digests](responses.json) · [Scores](test.json) · [Recount](recount.json)

## A worked example in two languages

On the English note both text and pictures gave five exact quotations, the correct difference of 43 and a refusal to supply a company name absent from the page. The Chinese reader returned **147张, 51个, 109张, 66张**. Each contains the correct quantity with a Chinese counting word. The fixed count below requires just the digits. It credits only the refusal on the seventh question. The model also declined the year and quoted a sentence about 66 instead of calculating the difference. The Chinese template for the shorter page supplied 张 a second time. Its duplicate classifiers and failed calculation are visible in the saved page.

| Actual marks | English | Chinese |
| --- | --- | --- |
| First question | ![How many scans?](example/en/q1.png) | ![留出了多少张扫描件？](example/zh/q1.png) |
| First reply | ![147](example/en/picture1.png) | ![147张](example/zh/picture1.png) |
| Difference, full page | ![43](example/en/picture6.png) | ![Quotation in place of a difference](example/zh/picture6.png) |
| Difference, joined page | ![43 from two replies](example/en/picture-joined.png) | ![66张 from the joined page](example/zh/picture-joined.png) |

The example uses the project's [report on reading receipts](../marked-evidence/example/read.json). The English and Chinese versions have the same facts. These are examples written to show how to ask a question. They are separate from the film test. The browser and command can take the same files, a page at a time.

[English page](example/en/page.png) · [Chinese page](example/zh/page.png) · [English questions](example/en/input.json) · [Chinese questions](example/zh/input.json)

| Question | English text | English pictures | Chinese text | Chinese pictures | Expected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | [147](example/en/typed1.png) | [147](example/en/picture1.png) | [147张](example/zh/typed1.png) | [147张](example/zh/picture1.png) | 147 |
| 2 | [51](example/en/typed2.png) | [51](example/en/picture2.png) | [51个](example/zh/typed2.png) | [51个](example/zh/picture2.png) | 51 |
| 3 | [109](example/en/typed3.png) | [109](example/en/picture3.png) | [109张](example/zh/typed3.png) | [109张](example/zh/picture3.png) | 109 |
| 4 | [66](example/en/typed4.png) | [66](example/en/picture4.png) | [66张](example/zh/typed4.png) | [66张](example/zh/picture4.png) | 66 |
| 5 | [2019](example/en/typed5.png) | [2019](example/en/picture5.png) | Decline | Decline | 2019 |
| 6 | [43](example/en/typed6.png) | [43](example/en/picture6.png) | [五字段阅读器读对了66张](example/zh/typed6.png) | [五字段阅读器读对了66张](example/zh/picture6.png) | 43 |
| 7 | Decline | Decline | Decline | Decline | Decline |

| Language | Input | Right of 7 | Same as typed | Joined result | Located difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| en | typed | 7 | — | "43" | Yes |
| en | eqg | 7 | 7 | "43" | Yes |
| en | ids | 7 | 7 | "43" | Yes |
| en | picture | 7 | — | "43" | Yes |
| zh | typed | 1 | — | "66张" | No |
| zh | eqg | 1 | 7 | "66张" | No |
| zh | ids | 1 | 7 | "66张" | No |
| zh | picture | 1 | — | "66张" | No |

Same as typed requires the same input streams, decision, addresses, reply packet and emitted pixels. For the last two columns we put the actual answers to questions 3 and 4 in a shorter page and repeated question 6. Each operand must have the right location as well as yielding the right difference. The supplied wording connects two streams. A user chose the intermediate questions.

[English joined page](example/en/joined.png) · [Chinese joined page](example/zh/joined.png) · [All answers](worked.json) · [Example plan](worked.md)

## Reproduction

The local reader is available as **English & Chinese · Answer or calculate** under `ilm-glyphs` or `Reader("unified")` in Python. Its [browser test](application.json) compared 16 installed readings with the saved results at desktop and phone widths. That test includes errors and checks the decision, address and emitted glyph packet. It does not establish that an accepted answer is reliable.

[Training](fit.json) · [Earlier observations](projection.json) · [Machine-checked statements](kernel.json) · [Code](../../../research/retained_answers/)
