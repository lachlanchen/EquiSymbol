# Finding an entry and writing with its pictures

An illustrated answer depends on two decisions. The reader chooses an article and the writer chooses which parts of it to return. With the intended entry in view, a writer using the two small visual encoders returned the name, reading and both original pictures in the requested order in 1,015 of 1,024 replies. When an unmodified Qwen chat model had to request the entry first, the same writer completed only 16. The compact model trained in this repository was a much better catalogue reader. **No assisted writer met the registered end-to-end release rule.**

[Design](design.md) · [Training](training.md) · [Scoring](measurement.md) · [Joint release](freeze.json) · [Scores](result.json) · [Independent recount](recount.json)

## Drawings among words

The source page is a sequence of typed marks and original rectangles. A drawing has a temporary address in that sequence. The direct writer assigns probability to the drawing by adding the contributions from its occurrences. A second writer types a local number in brackets and leaves the interface to resolve it. Both have the same picture bank. A third version of the direct writer uses the native sensors alone in place of Qwen vision. All three use the frozen language component of [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The existing [compact writer](../illustrated/) uses its own language model trained from random initialization.

Each of the three new adapters learned from [129,440 examples](training.json) in 24,430 families, with 55,829 distinct drawings. English roots, affixes, word histories, Chinese formation records, picture series and visual transfer examples contribute to training. The same ordered examples and 4,045 updates were used in each run. The figures below count the components in each fitted writer including frozen parameters. They exclude the separate title service, storage for the library, and any additional models loaded by the interactive desk.

| Writer | Trained parameters | Total | Time on one RTX 4090 D | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Direct](direct.json) | 2,267,746 | 2,131,674,160 | 46.4 min | 9.39 GB | 14.71 GB |
| [Numbers](handles.json) | 1,872,481 | 2,131,278,895 | 46.9 min | 9.44 GB | 12.15 GB |
| [Native sensors with Qwen language](small.json) | 2,071,138 | 1,724,520,496 | 46.3 min | 8.93 GB | 14.24 GB |

The smaller writer saves 407,153,664 parameters (19.1%) relative to direct. The principal saving comes from removing the 406,957,056-parameter visual encoder. The temporary equidistant addresses are shared by the trials, so their contribution cannot be estimated here.

## With the entry supplied

The [panel](panel.json) contains 256 characters and 779 historical drawings. Each entry received four requests, English and Chinese with two opposite stage orders in each language. A reply needed the head, a tone-marked reading, valid text, natural termination and exactly the two requested rectangles in order, with all RGBA bytes intact. Each language column requires both orders on the same character. The last two columns count individual replies, adding the complete numbered source statement to the final column.

| Writer | English /256 | Chinese /256 | All four /256 | Replies /1,024 | With source statement /1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 249 | 199 | 195 | 950 | 950 |
| Direct | 256 | 252 | 252 | 1020 | 1012 |
| Numbers | 255 | 253 | 252 | 1020 | 1012 |
| Native sensors with Qwen language | 254 | 250 | 250 | 1015 | 1003 |

All 256 families occurred in the older compact writer's training. We excluded the families, exact question matches and the 779 illustrated inputs from the three new adapter fits. Pretraining exposure is unknown. A source statement may describe a mnemonic. The principal assessment checks neither the historical accuracy of the source nor the interpretation in the rest of the reply. With a matched statement restricted to the formation and analysis categories, the counts were 862, 917, 917 and 913 respectively across all 1,024 requests.

Reversing the order of the captioned portfolio left the smaller assisted writer at 255 English and 256 Chinese complete pairs. Moving the pictures beneath fixed captions gave 254 and 251. The latter test counts adherence to the modified page, including its false associations. A [separate edition check](../visible-law/source/) flags altered drawings without changing what the model emits.

Direct and numbers completed the same total of replies. The paired 95% intervals for direct minus numbers on both orders were 0 to +1.17 percentage points in English and −2.34 to +1.56 in Chinese. The smaller writer trailed direct by two complete pairs in each language. Its intervals were −1.95 to 0 in English and −3.13 to +1.56 in Chinese. The Chinese lower limit narrowly missed the prespecified −3 point margin. We resampled families 10,000 times. None of these results establishes a general advantage from returning a drawing directly. Direct output does provide a way to preserve an unknown symbol across the interface.

## Finding the page

The [common lookup](consultations.json) attempted to generate the title before writing. On the 1,024 requests, unmodified Qwen returned an indexed title 18 times, 16 of them correct. The compact model returned an indexed title 885 times, 853 correct. Asking took 302.55 and 36.51 seconds in total respectively, separately from loading and writing. The 1,006 ordinary Qwen fallback calls had no access to drawings. They took an additional 5,729 seconds, and 1,004 reached the output cap. Such replies received no illustrated credit. This is a failure on the specific catalogue prompt and fallback settings.

| Lookup and writer | English /256 | Chinese /256 | Evidence |
| --- | ---: | ---: | --- |
| Qwen and compact | 0 | 5 | Generated |
| Qwen and each assisted writer | 0 | 6 | Generated |
| Compact and compact | 246 | 136 | Generated |
| Compact and direct | 252 | 171 | Reconstructed |
| Compact and numbers | 251 | 170 | Reconstructed |
| Compact and smaller assisted writer | 250 | 169 | Reconstructed |

The [composition check](addresses/composition.json) reproduced 10,240 existing success indicators. The [calculation](addresses/plan.md) requires the right entry. A wrong lookup always scores zero, while a correct lookup can reuse the response to the physically identical supplied page. The last three rows therefore describe the registered score with fixed stored responses. They do not measure fresh interactive decoding or what a wrong-page answer would say.

Of 87 Chinese pair failures with the compact reader and smaller assisted writer, **81 could be recovered by finding the right record alone**. The reader found the right record twice but the writer failed on four pairs. Two more failed at both stages. Changing the reader from Qwen to the compact model with this writer improves the reconstructed score by 63.67 points (95% interval 57.81 to 69.53) in Chinese and 97.66 points (95.70 to 99.22) in English. A [fresh comparison on different drawings](../illustrated-dialogue/) tests that combination directly.

## What changes when drawings are hidden?

These are repeated [visual transfer tasks](../local-vocabulary/). Each entry shows complete replies with visible and hidden picture content. In the hidden condition local addresses remain available.

| Writer | Different handwriting /980 | Partial substitutions /512 | Whole substitutions /512 |
| --- | ---: | ---: | ---: |
| Direct | 400 / 119 | 366 / 362 | 485 / 481 |
| Numbers | 378 / 139 | 369 / 371 | 486 / 487 |
| Native sensors with Qwen language | 398 / 139 | 367 / 364 | 487 / 488 |

The retained addresses and context nearly suffice on the substitution tasks. On different handwriting the smaller writer gains 26.43 percentage points from the visible drawings (95% interval 21.63 to 31.33), yet misses 582 of 980. A repeated address, a new sample of the same sign and an accurate explanation are distinct challenges.

## One question at a time

On the [first 16 families](single-request.md) both writers reproduced every action, visible answer, reading, stop and picture sequence in [64 individual GPU requests](interactive/result.json). Direct completed 64 and the smaller writer 62. These are repeated requests with the original entries supplied.

| Writer | Load | Median reply | 90th percentile | Peak allocated |
| --- | ---: | ---: | ---: | ---: |
| [Direct](interactive/direct.json) | 7.49 s | 2.22 s | 3.82 s | 4.40 GB |
| [Native sensors with Qwen language](interactive/small.json) | 5.83 s | 1.78 s | 3.14 s | 3.59 GB |

These times include assembly of the illustrated reply. They exclude title search, web transport and display. The primary [decision](result.json) remains unchanged. Individual requests are an engineering check. The raw exchanges, questions and source images stay local.
