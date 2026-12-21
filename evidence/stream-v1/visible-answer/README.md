# Quoting the answer from the writer’s own marks

[Design](protocol.md) · [Controls](controls.md) · [Likelihood](derivation.md) · [Training](training.json) · [All outputs sealed](answers.json) · [Scores](result.json) · [Independent verification](recount.json) · [Six examples](examples/) · [Command](../../../models/glyph-stream/visible-answer/)

**The writer already had the answer in 257 of 336 cases. The visual reader delivered 256 of them.** The original reply passed the earlier strict check on 36. A text rule also obtained 256, on exactly the same questions. Changing how the same replies were printed cost the visual layer 69 successes. Use the layer to quote from the writer’s usual glyph stream. Keep the original reply visible and treat a quotation as something the writer said, even when it is wrong.

## What the reader receives

The writer answered each question once per photograph under each policy, for 1,344 separate calls. Photo kept the photograph. Choice used the [earlier decision](../print-reading/decision.json) between that image, the camera's transcription and the two together. It used no answer information. The installed page reader received the printed question alone without a reference page, leaving its page update inactive. The earlier batched model that provided teaching examples differs from this writer.

Each of the six rows requires **both prints** of a question to pass. There were 112 questions per collection, ranks 145–256 of the earlier test lists, outside both earlier single-request comparisons. They had been tried in batches. The original model's wider pretraining exposure is unknown. No item from this comparison was used to train the layer. Twelve Chinese questions had a masked training pattern in common with the earlier material. Excluding them left 67 of 100 visual successes under Choice. All attempts count. No correction was applied to any generated answer.

| Collection | Input | Original | Whole | Position | Digital rule | Visual | Reprinted | Available |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Choice | 3 | 0 | 4 | 79 | 79 | 32 | 80 |
| Ape210K | Choice | 20 | 0 | 27 | 78 | 78 | 67 | 78 |
| ARC Easy | Choice | 13 | 13 | 93 | 99 | 99 | 88 | 99 |
| GSM8K | Photo | 42 | 0 | 32 | 65 | 64 | 53 | 67 |
| Ape210K | Photo | 23 | 0 | 9 | 39 | 39 | 33 | 40 |
| ARC Easy | Photo | 1 | 1 | 79 | 89 | 89 | 77 | 89 |

**Original** allows a final numerical line after work on arithmetic questions and requires the bare option on science questions. **Whole** always requires the bare answer. **Position** sees seven location and length features. **Visual** sees those features and a 12 × 12 rendering of each cell. It sees no question or spelling. Both had identical starting weights, 25,858 parameters each and 1,620 updates. **Digital rule** sees the spelling but no task. It takes an initial standalone capital, otherwise the final number. **Reprinted** shows the same completed replies in Noto Serif CJK SC, centred and rescaled, with whitespace as blank cells. **Available** requires a complete, bounded occurrence and a valid stop on both prints. The quotation cannot improve on this ceiling.

## Which changes held up?

On Choice, counts of gains and losses for the visual layer versus the original check were 76/0, 58/0 and 86/0 in table order. Against the equally trained position control they were 75/0, 51/0 and 6/0. All six prespecified lower limits were positive. These are paired percentile intervals from 10,000 draws of questions within each set, conditional on one set of trained weights. The narrowest comparison, against position on ARC Easy, had a 95% interval of **+1.8 to +9.8 percentage points**. Neither the task-aware relaxed rule in the primary analysis nor the simpler digital rule in the secondary analysis differed from Visual on any two-print Choice outcome. The additional five-point non-inferiority test against the relaxed rule passed on all three sets. On Photo the two digital rules each gained a single English problem over Visual, with no other paired differences. If the spelling is already reliable and the allowed answer formats are known, the rule is a cheap alternative.

On individual Choice photographs the original replies reached the length limit 83 times in 672 requests. Another 56 completed replies lacked the value. Visual missed only five available values and returned 528. On both prints together, 79 questions lacked an eligible value on at least one print. One further question was lost in selection. More accurate location alone could recover at most that one question.

The reprint changed the selected interval in 182 of 589 completed Choice replies. It cost 47, 11 and 11 two-print successes, with no gains. Reprinting changes shape, scale and spacing together. One of the 200,068 reprinted cells across both input policies lacked a font entry and was retained as blank. It would be incorrect to generalise the primary result to other glyph styles.

## What ran

The two selectors were fitted on 2,573 responses to 525 teaching questions. The full reader contained 2,134,183,017 parameters, including the inactive 2,605,056-parameter page update and the camera and view selector. Adding the visual quotation layer brought the installed count to 2,134,208,875. The layer can run on a previously written reply. It cannot replace the language model.

All 1,344 single requests with both quotation methods took 1,694.21 seconds after loading, with a peak allocation of 4.10 GiB on one RTX 4090 D. The Choice calls took 679.10 seconds for the writer, plus 2.44 seconds to select and pack the visual intervals. The corresponding Photo times were 861.47 and 2.95 seconds. These times exclude model loading. A separate one-core check of the digital rule took 0.064 seconds for 1,076 completed replies already available in text. These are different interfaces. The times do not establish a speed advantage for the visual method.

The independent reconstruction loaded both fitted states with NumPy and counted 147,963,466 legal intervals. Rebuilding the network in double precision changed no winner. Exhaustive probabilities from the original scores differed from the linear pass by at most $2.34\times10^{-15}$. The original output bytes and every extracted pixel matched. The first independent count stopped over one diagnostic occurrence. A period immediately before a line break was taken as a decimal point on the next line. A [newline fixture](../../../tests/test_visible_answer_recount.py) now covers that case. The original receipts, weights, grades and decisions stayed fixed. Every primary total and interval then reproduced.

## A wrong answer in a precise location

![The response to the photographed shelf question](../print-reading/single/2/altered-photo/answer.png)

![The two quoted digits](examples/2/altered-photo/answer.png)

The original question described three shelves of eighteen books, with seven borrowed. The reader found the location of 53 with 99.98% of the interval probability. The correct answer was 47. [Showing the camera's other view](examples/) changed what the writer said. A more confident extraction could not repair the calculation.
