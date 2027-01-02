# One update across reading, translation and calculation

The [reading application](../studio-ink/) shares a decoder. It changes its learned query and value weights to translate. The [two arithmetic responses](../written-numbers/) also use distinct fitted weights. This creates a routing problem when several requests require the same language model. Can a single set of weights do all four jobs? We change the sharing of the updates during training. We hold the camera, visible alphabet, pretrained Qwen3 4B Instruct 2507 projection, question instructions and output rules fixed for each task. We test known task instructions. Task recognition from a free conversation is a separate question.

## Training

Restore the projected decoder from its original pretrained state, with the same seed and initialization as in [arithmetic](../written-numbers/training.md). Learn **one** rank-eight query and value update in each of the upper 18 blocks. Use no weights from the separately fitted specialists. Give a single AdamW optimizer all the original updates of four courses in the following order for breaking ties.

1. [Reading and missing evidence](../answer-runs/), 7,274 batches.
2. [English to Chinese translation](../phrase-ink/), 937 batches.
3. [Number](../written-numbers/), 1,674 batches.
4. [Work](../written-numbers/), 1,674 batches.

Keep the examples, masks, width, order and repetition count of each original batch. Give batch j, numbered from zero within n batches of its course, the time (2j+1)/(2n). Train in ascending order of this rational number. Check the largest discrepancy between observed and proportional counts over every prefix of training. This schedule preserves the exposure of the four courses including the long worked replies. The course sizes determine their proportions. It does not try to make the loss contributions equal.

Use the original run cross entropy, gradient norm limit 1, AdamW with betas 0.9 and 0.95, epsilon 1e-8 and weight decay 0.01. Apply one original 5% warm-up and cosine decay with a peak of 0.00006 and final 0.000006 across the 11,559 updates. In a disposable fit test the largest padded input and target loads of each course and verify finite updating gradients. Discard those weights. Compare only the final state of the new full fit. Verify the frozen projection, parameter counts, all supervision totals and a fresh weight restore. The intervention includes sharing optimizer history and a learning rate schedule. It cannot separate these effects.

## Original materials and scoring

Reopen the original source packets and use the previous prediction settings with their existing physical alphabets. Use the same update throughout all four tasks. Give no reference, generated draft from another arm or original electronic transcription alongside a picture. Bind all new predictions, stops and ink before the new score join. Compare each with its own trained specialist on the same inputs. Check the marks seen on reopening. Missing, capped or unreadable predictions remain in the study. Keep records containing copyrighted question or answer material locally. Publish hashes, code and aggregate results.

* Reading uses the page-constrained writer and all 1,910 questions, with the original camera recordings. Compare the two upright exact scores separately and the correct refusals on the absent half of each of the English, Chinese and external support sets. Also give positive exact scores on the three support sets, cross-language questions, tilt and traditional script. Keep the exchange control and the museum panel separate.
* Translation uses the adapted run setting and all 329 typeset passages in 68 documents plus the original screen and document panels. Compare pictured mean line chrF2 on the typeset collection, the fraction completing, digit retention and the typed result. Publish no new human meaning claim.
* Calculation uses Number and Work on each of the 400 changed-value problems and the English and Chinese MGSM translations of 250 problems, both pictured and typed. Compare each trained response form with its own specialist. Require the original strict answer and stop. Also report exact equation checks for Work, four-out-of-four families and transfer by language. These benchmarks overlap. Never pool their denominators.

These are repeated panels. The reading and translation specialist results were known before this comparison. The arithmetic specialist comparison was registered and training was under way. This comparison assesses retention, with no claim of fresh task discovery. Check cross-course exposure to other tasks' held requests where matching is possible. Report any collisions without using their answers to select a checkpoint. Exposure during prior training of the body remains unknown.

## Decision

Differences are joint minus separate on paired observations. Use PCG64 seed 30270514, 10,000 resamples with replacement and two-sided percentile 95% intervals, keeping articles, documents and changed-value templates together and evaluating the original item-weighted means. In each pictured primary comparison require at most three percentage points lost on each upright reading language, each of the three absent subsets and each calculation form on the changed-value collection. For typeset translation allow at most 0.02 chrF2 lost and require at least 95% completion. Check positive support reading and MGSM separately as safeguards. Flag any loss exceeding five points in these groups. Give both point and interval decisions. To recommend switching the application require every primary lower bound at or above its margin, the absolute completion floor and no safeguard flag. Otherwise keep the current defaults, identify which abilities changed and preserve the shared model for explicit use. A successful retention result still requires separate evidence of the tasks' absolute usefulness.

Report the trainable footprint of a single state, the storage of all alternatives, the size of the complete system, the actual computation and the runtime. Saving three sets of small weights cannot by itself speed up one forward pass or shrink the pretrained body. Limit each stage to three hours on one host core without swap, 14 GiB host memory, 22 GiB allocated on one RTX 4090 D, 2 GiB new storage and at least 48 GiB free.
