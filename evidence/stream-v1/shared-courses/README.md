# A single set of learned weights for reading, translation and calculation

One fixed update handled reading, translation, short calculations and worked solutions. Each of the eight observed differences was within the prespecified tolerance. Three paired intervals still allowed larger losses. We retained the task-specific updates in [Glyph Studio](../../../docs/illustrated.md).

[Protocol](protocol.md) · [Schedule and proof](balance.md) · [Implementation](../../../research/shared_courses/) · [Combined scores](score.json) · [Recount](check.json)

## One restore

We restored the [projected Qwen3 4B body](../answer-runs/) with a visual alphabet of single marks and longer runs. The shared model learned one rank-eight update to query and value in its last 18 layers. It saw every original training batch of each task. Its single AdamW optimizer used a common schedule. No fitted specialist update initialized this model. Only the final weights were used. Each task kept its instruction, camera input and decoding rules. The application knows which task the user requested.

Own uses a separately fitted state for each of the four tasks. Keeping these four states costs 5,898,240 adjustable parameters. Sharing reduces that to 1,474,560. Both systems use the same 3,946,300,416 active pretrained parameters. Relative to one body with the four updates this saves about 0.11%. The active parameter count per request does not fall.

| Course | Rows | Examples | Targets | Updates | Max lag | Mean training loss (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| read | 56,748 | 56,748 | 315,667 | 7,274 | 1.1233 | 0.2936 |
| translate | 24,576 | 24,576 | 492,641 | 937 | 0.5746 | 1.9617 |
| Number | 7,372 | 22,116 | 73,125 | 1,674 | 0.6424 | 0.8609 |
| Work | 7,372 | 22,116 | 820,971 | 1,674 | 0.6424 | 0.1974 |

Targets count the supervised runs, including stop. Max lag counts batches, the largest absolute departure from the expected number over all training prefixes. These losses have different target distributions. A lower value on a different course does not measure a quality advantage.

## Eight primary comparisons

Each difference is Shared minus Own in percentage points, with a paired 95% interval. For translation, Own and Shared give 100 times mean line chrF2. The remaining rows count correct stopped replies or correct refusals. The last column counts items with an improvement or a loss. We drew whole article groups, translation documents or calculation families 10,000 times with replacement and divided total score by total observations in each draw.

| Panel | Items | Groups | Own | Shared | Change [95% interval] | Better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English support · negative | 128 | 35 | 108 | 108 | 0.00 [-2.34, +2.34] | 1 / 1 |
| External support · negative | 128 | 128 | 118 | 117 | -0.78 [-3.91, +1.56] | 1 / 2 |
| Chinese support · negative | 128 | 35 | 104 | 105 | +0.78 [-1.60, +3.79] | 2 / 1 |
| GSM-Symbolic · image · Number | 400 | 100 | 69 | 66 | -0.75 [-3.00, +1.50] | 9 / 12 |
| GSM-Symbolic · image · Work | 400 | 100 | 258 | 253 | -1.25 [-5.25, +2.75] | 23 / 28 |
| typeset · image | 329 | 68 | 29.65 | 30.26 | +0.61 [-0.33, +1.62] | 115 / 128 |
| English | 256 | 48 | 216 | 213 | -1.17 [-3.94, +1.59] | 3 / 6 |
| Chinese | 256 | 128 | 173 | 178 | +1.95 [-0.78, +5.08] | 10 / 5 |

The required margins were two chrF2 points for translation and three percentage points for exact responses or refusals. The English reading interval extended down to −3.94 points, the external refusal interval to −3.91 and the Work interval to −5.25. The limit was −3 for all three. Every other primary lower bound met its limit, including Number exactly at −3. Translation exceeded the 95% completion rule. No positive-evidence set or translated arithmetic set lost more than five points in its observed score. We cannot yet exclude a larger loss on those three outcomes.

## Reading

| Panel | Items | Groups | Own | Shared | Change [95% interval] | Better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Museum | 48 | 24 | 39 | 39 | 0.00 [-6.25, +6.25] | 1 / 1 |
| Other museum page | 48 | 24 | 0 | 0 | 0.00 [0.00, 0.00] | 0 / 0 |
| English support · positive | 128 | 35 | 102 | 99 | -2.34 [-6.35, +1.57] | 2 / 5 |
| External support · positive | 128 | 128 | 28 | 28 | 0.00 [-3.93, +3.91] | 4 / 4 |
| Chinese support · positive | 128 | 35 | 66 | 63 | -2.34 [-6.92, +0.81] | 1 / 4 |
| Slanted English | 96 | 48 | 80 | 77 | -3.13 [-9.38, +4.17] | 2 / 5 |
| Slanted Chinese | 96 | 48 | 65 | 63 | -2.08 [-5.21, 0.00] | 2 / 4 |
| Traditional | 246 | 123 | 109 | 111 | +0.81 [-1.22, +3.25] | 5 / 3 |
| Cross-language | 96 | 48 | 61 | 57 | -4.17 [-9.38, 0.00] | 1 / 5 |

The fixed update gave five more exact Chinese answers and three fewer English ones. The net changes conceal both gains and losses. For Chinese the writer gained ten and lost five. For English it gained three and lost six. On 48 museum questions each writer had 39 hits. One gain offset one loss. The other-page row counts literal matches to the original answers after exchanging the page. Both systems had zero. Refusals on those pages were 47 of 48 with individual updates and 48 of 48 with one.

## Translation

| Panel | Items | Groups | Own | Shared | Change [95% interval] | Better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| document · image | 87 | 87 | 24.74 | 24.86 | +0.11 [-0.38, +0.61] | 44 / 43 |
| document · typed | 87 | 87 | 24.82 | 24.96 | +0.13 [-0.36, +0.64] | 44 / 43 |
| screen · image | 43 | 43 | 25.98 | 27.01 | +1.04 [-2.03, +3.90] | 13 / 16 |
| screen · typed | 43 | 43 | 26.65 | 28.67 | +2.02 [-0.95, +5.31] | 16 / 16 |
| typeset · typed | 329 | 68 | 29.74 | 30.37 | +0.63 [-0.32, +1.65] | 116 / 128 |

Line completion requires a nonempty reply and an end. Eligible counts examples with the same sequence of numbers in the source and reference. Sequences requires that whole sequence in the generated output. Hits also counts individual matching numbers in examples where the source and reference differ. We record them against the number supplied by the references.

| View | Parts | Own ends | Shared ends | Eligible | Own sequences | Shared sequences | Supplied | Own hits | Shared hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| document · image | 1103 | 1087 | 1097 | 13 | 7 | 8 | 252 | 221 | 227 |
| document · typed | 1103 | 1088 | 1094 | 13 | 7 | 8 | 252 | 222 | 230 |
| screen · image | 43 | 43 | 43 | 3 | 3 | 3 | 10 | 7 | 7 |
| screen · typed | 43 | 43 | 43 | 3 | 3 | 3 | 10 | 7 | 7 |
| typeset · image | 329 | 328 | 327 | 57 | 56 | 55 | 107 | 95 | 96 |
| typeset · typed | 329 | 328 | 328 | 57 | 56 | 55 | 107 | 95 | 96 |

Typeset similarity increased by 0.0061 chrF2. The writer completed 327 of 329 pictured lines, down from 328. It reproduced the whole reference number sequence in 55 of 57 eligible cases. Both writers gave an exact full translation on just two lines by the recorded rule. The similarity score does not measure preservation of meaning.

## Calculation

| Panel | Items | Groups | Own | Shared | Change [95% interval] | Better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MGSM English · image · Number | 250 | 250 | 89 | 85 | -1.60 [-5.20, +2.00] | 8 / 12 |
| MGSM English · image · Work | 250 | 250 | 174 | 171 | -1.20 [-5.20, +2.80] | 11 / 14 |
| MGSM English · typed · Number | 250 | 250 | 89 | 85 | -1.60 [-5.20, +2.00] | 8 / 12 |
| MGSM English · typed · Work | 250 | 250 | 174 | 171 | -1.20 [-5.20, +2.80] | 11 / 14 |
| GSM-Symbolic · typed · Number | 400 | 100 | 72 | 71 | -0.25 [-2.50, +2.00] | 10 / 11 |
| GSM-Symbolic · typed · Work | 400 | 100 | 264 | 252 | -3.00 [-7.00, +1.00] | 21 / 33 |
| MGSM Chinese · image · Number | 250 | 250 | 71 | 72 | +0.40 [-3.20, +4.00] | 10 / 9 |
| MGSM Chinese · image · Work | 250 | 250 | 157 | 154 | -1.20 [-5.20, +2.80] | 12 / 15 |
| MGSM Chinese · typed · Number | 250 | 250 | 69 | 73 | +1.60 [-2.00, +5.20] | 12 / 8 |
| MGSM Chinese · typed · Work | 250 | 250 | 158 | 161 | +1.20 [-3.20, +5.60] | 16 / 13 |

| View | Own caps | Shared caps | Own families | Shared families | Own sound | Shared sound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MGSM English · image · Number | 0 | 0 | 89 | 85 | — | — |
| MGSM English · image · Work | 2 | 3 | 174 | 171 | 171 | 167 |
| MGSM English · typed · Number | 0 | 0 | 89 | 85 | — | — |
| MGSM English · typed · Work | 2 | 3 | 174 | 171 | 171 | 167 |
| GSM-Symbolic · image · Number | 0 | 0 | 5 | 4 | — | — |
| GSM-Symbolic · image · Work | 1 | 2 | 52 | 46 | 257 | 250 |
| GSM-Symbolic · typed · Number | 0 | 0 | 5 | 5 | — | — |
| GSM-Symbolic · typed · Work | 1 | 2 | 54 | 45 | 261 | 249 |
| MGSM Chinese · image · Number | 0 | 0 | 71 | 72 | — | — |
| MGSM Chinese · image · Work | 4 | 1 | 157 | 154 | 153 | 151 |
| MGSM Chinese · typed · Number | 0 | 0 | 69 | 73 | — | — |
| MGSM Chinese · typed · Work | 2 | 0 | 158 | 161 | 153 | 158 |

Families counts those correct on every printed variant of a template, or individual questions for MGSM. Sound requires a valid stopped calculation with a correct answer, all explicit equalities true and the last equality agreeing with the final field. This tests the displayed arithmetic. It cannot tell whether the operation chosen was justified by the question.

Shared recovered 23 pictured problems missed by Work and lost 28 that Work had solved. The number of templates correct on all four variants fell from 52 to 46. Requiring a correct final field with valid arithmetic gave 250 of 400 against 257. Across the two MGSM languages Work lost three pictured solutions in each.

## What was already present

Each cell counts complete normalized inputs found in a training field of the indicated type. The screen uses actual training runs. It folds compatibility forms and case and retains letters and digits. It includes short prompts, incomplete readings and repeated sources. Empty fields have no identity. The views of one request can share text. Translation rows count field windows and arithmetic rows count inputs before the choice of response format.

| Input | Requests | Missing | Page | Question | Translation | Calculation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calculate_picture | 900 | 0 | 0 | 0 | 0 | 0 |
| calculate_typed | 900 | 0 | 0 | 0 | 0 | 0 |
| page | 1910 | 0 | 0 | 0 | 0 | 0 |
| question | 1910 | 0 | 0 | 0 | 0 | 0 |
| translate_picture | 1475 | 0 | 0 | 0 | 0 | 0 |
| translate_typed | 1475 | 0 | 0 | 0 | 0 | 0 |

The screen found zero exact matches across these normalized complete inputs. It cannot rule out related passages, paraphrases or overlap in the prior training of the language model. These evaluations reuse established panels. The first attempt at the screen checked the camera recording against the digest of the browser reader and stopped before comparing fields. The error log has SHA-256 `d53789e8ca8248baa887047abc3a5a81e9228dbc3af181f7d739f2543bc7696b`. The [corrected check](https://github.com/lachlanchen/EquiSymbol/commit/120d10e4872f2e997fa78696a4e4f0bb22597e80) verifies the 1,910-request camera recording. Its regression test keeps the two addresses distinct.

## Checks and cost

We verified the state before and after every task and reopened the emitted marks before joining labels. The calculation scorer and a separate parser agreed on every result. The check reconstructed all 11,559 updates from the log and all 6,428 comparisons, with 32 independently resampled intervals. Maximum absolute discrepancy 1.34e-16. One host core, no swap and one RTX 4090 D for GPU stages. Board readings include other activity on that device.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [screen](screen.json) | 94.20 | 93.71 | 1.98 | — | — |
| [preflight](preflight.json) | 44.71 | 32.34 | 5.80 | 12.56 | 0.0011 |
| [fit](fit.json) | 2715.81 | 2702.27 | 5.31 | 12.61 | 0.2235 |
| [outputs](outputs.json) | 768.19 | 755.93 | 5.73 | 10.17 | 0.0433 |
| [verify](verify.json) | 200.19 | 199.69 | 2.27 | — | — |
| [score](score.json) | 27.52 | 27.40 | 1.00 | — | — |
| [check](check.json) | 0.35 | 0.34 | 0.53 | — | — |
