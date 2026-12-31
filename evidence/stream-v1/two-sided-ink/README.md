# Reading Chinese around a withheld mark

Reading in both directions helped on two Chinese fonts. The Dense predictor raised exact responses from 127 to 142 of 904 pictured questions. It repaired 25 answers and spoiled 10. The improvement of 1.66 percentage points has a paired 95% interval of 0.44 to 2.88. Only 16 of 452 pictures yielded two correct answers.

[Study plan](protocol.md) · [Camera](../../../equisymbol/side_camera.py) · [Two projection laws](law.md) · [Fit and evaluation code](../../../research/two_sided_ink/) · [All scores](result.json)

## The same printed questions for every reader

The 226 [published stories](../story-layout/) and their earlier scores were already known. Here each page has a newly rendered pair of question pictures in the same typeface. Each of the two fonts contributes 452 answer attempts. The compositor retained line breaks on the pages and supplied no bounding boxes to the reader. These are rendered documents. The Both column counts pictures with two correct answers. An exact answer disregards whitespace and requires the rest of one annotated answer. For location we require this too and require the chosen cuts to contain at least 80% of that occurrence’s printed centres, with at least 80% of all centres in the cuts belonging to it. The F1 measure counts overlapping characters, or words for English.

| Method | Questions | Exact | Both | Exact and located | F1 (%) | Edits / 100 | Delivered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forward | 904 | 127 | 15 | 119 | 24.45 | 19.54 | 904 |
| Counts | 904 | 131 | 12 | 123 | 25.22 | 18.41 | 904 |
| Dense | 904 | 142 | 16 | 134 | 26.11 | 17.01 | 904 |
| Product | 904 | 135 | 14 | 128 | 25.12 | 17.66 | 904 |

| Font | Forward | Counts | Dense | Product |
|---|---:|---:|---:|---:|
| UKai | 114 | 117 | 121 | 117 |
| Long Cang | 13 | 14 | 21 | 18 |

Forward reuses [directed adjacent pairs](../reading-chain/). Counts smooths adjacent counts from the enlarged course. Dense and Product infer each proposed mark from the marks on both sides, add the same bounded correction to the camera loss and make a single pass over the original proposals. All four reuse the camera cuts, questions, order and final answer reader. The counters below refer to changed answer packets, corrections and losses. Displaced gives each method a page from another story. Intervals resample 226 whole stories with replacement, keeping both questions and both prints together.

| Contrast | Change in exact (points) | Fewer edits / 100 | Changed | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Dense minus Forward | 1.66 [0.44, 2.88] | 2.57 [2.40, 2.75] | 260 | 25 | 10 |
| Product minus Forward | 0.88 [−0.22, 1.99] | 1.93 [1.77, 2.10] | 251 | 17 | 9 |
| Counts minus Forward | 0.44 [−0.66, 1.55] | 1.16 [1.00, 1.32] | 249 | 16 | 12 |
| Dense minus Counts | 1.22 [0.22, 2.21] | 1.42 [1.30, 1.54] | 192 | 18 | 7 |
| Product minus Counts | 0.44 [−0.55, 1.44] | 0.78 [0.65, 0.91] | 191 | 12 | 8 |
| Product minus Dense | −0.77 [−1.77, 0.11] | −0.64 [−0.74, −0.54] | 172 | 7 | 14 |
| Dense minus Displaced | 15.60 [13.27, 18.14] | 0.00 [−0.61, 0.62] | — | — | — |
| Product minus Displaced | 14.82 [12.61, 17.15] | 0.00 [−0.64, 0.64] | — | — | — |

On UKai the reader still missed 331 of 452 answers and on Long Cang it missed 431. Moving the same questions to other stories left a single exact answer in either method. The comparison with Counts gives some evidence of a contribution beyond the size of the training corpus. It does not isolate the direction of reading from the length of the context or the capacity of the network.

The table of edits above pools signs. The paired differences average each passage’s edit fraction first. CIs are 95% percentile intervals over 10,000 draws for each comparison at a single fitted state. They omit variation across retraining and have no multiplicity adjustment.

## One course, two maps

The [course](course.json) used training material only from the [existing corpus](../surprising-ink/train-data.json), with an additional veto on matching runs of twelve visual addresses in these passages, questions and diagnostic lines. The screen discarded 502,659 Chinese Wikipedia windows and 763,498 MiniMind windows. It can miss matching material spanning a window boundary or in a different wording. The last, incomplete batch held 19 examples, which were omitted. The remaining 7,122,432 windows of 64 sites contain 403,854,848 known occurrences in 6,350 grid cells.

A shared causal attention network reads in both directions. Shifted states meet after four blocks. The predictor sees neither the actual centre mark nor its corrupted version. It can still see traces of a stroke in a neighbouring camera decision. During training we erase a tenth of the other marks in expectation, replace a tenth at random and redraw a single axis on a further tenth. Each update samples one prediction per four sites. We trained one full projection and one with an outer product per channel. The two runs share the initial attention weights and draw sequence. They use the terminal states. [Pilot checks](pilot.json) include changing centre observations and discarding all pilot updates.

| Fit | Map weights | Predictor weights | Targets | Updates | Training seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| [Dense](dense.json) | 1,572,864 | 3,587,520 | 100,967,497 | 27,822 | 363.0 | 2.25 |
| [Product](product.json) | 36,864 | 2,051,520 | 100,967,497 | 27,822 | 361.3 | 2.23 |

Product divides the map’s coefficient count by 42.7. The predictor as a whole shrinks by a factor of 1.75. The 1.6 s difference in update times is small compared with either run. Product gives 135 exact answers, seven fewer than Dense. Its lower confidence limit against the previous camera is below zero. Sharing these weights saved space but left the benefit to the reader uncertain.

These counts refer to the predictor alone. The optical and answer networks are shared, and a prepared implementation caches the same 8,192 × 192 table. Both timing records measure training updates on one RTX 4090 D. See the linked files for the full processes.

## Retention and broken reading order

| Group | Questions | Forward | Counts | Dense | Product |
|---|---:|---:|---:|---:|---:|
| Stories displaced | 904 | 1 | 1 | 1 | 1 |
| Earlier styles | 512 | 85 | 84 | 95 | 89 |
| English | 512 | 327 | 326 | 327 | 327 |
| Chinese | 512 | 175 | 174 | 175 | 175 |

The earlier styles group has both fields pictured. The two ordinary layout groups have typed questions. These are the original 128 passages per language in two layouts. All 1,536 Forward answer grades on those groups matched the previous CPU run. The [strip diagnostic](lines.json) counts edits across 9,216 signs per group. Each line was also checked against all possible grid addresses.

| Printed material | Forward | Counts | Dense | Product |
|---|---:|---:|---:|---:|
| passage | 321 | 352 | 342 | 352 |
| shuffled | 1009 | 1022 | 1051 | 1052 |

Forward made the fewest mistakes on both sets of short lines. Dense made 21 more edits on the intact lines and 42 more when order was broken. The benefit on pages does not extend to these strips.

## Application decision

Only Dense met all the criteria. Its 134 exact responses at the right location compare with 119 previously. We retain the original camera and test Dense as an [optional setting](application.md). The two fonts are printed imitations of handwriting. There is no evidence here about notes written by hand.

The [session pass](read.json) used one CPU core for 1834.2 seconds after loading. The [packet audit](seal.json) checked all four versions before the reference join. The [recount](check.json) reconstructed 13,376 question scores and 168 interval estimates. The original cases, responses and fitted states stay on the workstation.
