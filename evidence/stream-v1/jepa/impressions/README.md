# Matching a character that has no trained class

One drawing can point to another even when the training data contain neither character. Place 4,096 reference drawings in a new order and supply an impression from an unfamiliar face. A neural encoder with 310,224 parameters finds the right reference in **1,319 of 1,326** eligible Kaiti queries and **1,395 of 1,549** queries in the Jason Handwriting font. All 4,096 candidates compete in every comparison.

The positive result belongs to learning which pictures go together. Adding a masked JEPA-style objective gave a worse average result on Jason Handwriting and no clear gain on Kaiti.

[Load the encoder](../../../../models/glyph-stream/impressions/OPEN.md) · [Protocol before training](protocol.md) · [Numerical results](result.json) · [Independent count](recount.json)

## What the alphabet contains

The examples are interchangeable. The network maps a size-normalized observation to 128 coordinates. It compares that vector with pictures in a separate tape. The winning address can return the exact original, even if no character code accompanies it. A different reference page needs new embeddings but no weight changes. This differs from predicting an index in a learned list of names.

The source collection contains 20,975 distinct printed references in Noto Sans CJK SC. We split the identities into 14,831 for fitting, 2,048 for calibration and 4,096 for transfer. Training used 112,062 distinct impressions from up to ten typefaces. An identical measured picture appearing in evaluation could not be used in training. Both transfer faces and the calibration face were excluded from the fit. Font metadata supplied the training correspondence. No decomposition, radical label, OCR teacher, pretrained backbone or evaluation-time transcript entered the encoder.

| Face | Available queries | Pixel comparison | Learned top one | Learned top five |
|---|---:|---:|---:|---:|
| AR PL KaitiM GB | 1,326 / 4,096 | 96 | 1,319 | 1,326 |
| Jason Handwriting 6 | 1,549 / 4,096 | 303 | 1,395 | 1,512 |
| Long Cang, calibration | 675 / 2,048 | 22 | 651 | 673 |

The [source ledger](preparation.json) records missing glyphs for 67.6% of Kaiti and 62.2% of Jason queries. Rates apply only to available impressions. Letter shape, character frequency and font coverage can be related. Both transfer sets use fonts. The [pen study](handwriting/protocol.md) asks a different question.

For the first-seed control, Kaiti accuracy increased by 92.23 percentage points over centered pixel similarity (paired 95% interval 90.72 to 93.67), and Jason by 70.50 points (68.17 to 72.82). Every Kaiti miss ranked the right reference second. On Jason, 37 queries missed the first five and the lowest correct reference ranked 157th.

## What did masked prediction add?

We held out a square of four sites in a four-by-four observation grid and predicted the matching field in a complete impression printed in the reference face. The target network followed an exponential average of the encoder. The visible comparison on full images provided the same symmetric contrastive loss to all three models.

| Gradient from the covered sites | Kaiti, three runs | Jason, three runs | Final auxiliary loss, mean |
|---|---|---|---:|
| Detached, only the head learns from that objective | 1,319 / 1,319 / 1,322 | 1,395 / 1,399 / 1,366 | 0.2823 |
| Predict, gradient enters the visual encoder | 1,313 / 1,323 / 1,319 | 1,374 / 1,327 / 1,300 | 0.1289 |
| Moved, predict the preceding target under cyclic displacement | 1,321 / 1,320 / 1,318 | 1,377 / 1,378 / 1,346 | 0.3833 |

Counts within each cell follow seeds 604223–604225. All three networks started each seed from identical weights with matched draws. Predict minus Detached averaged −0.13 percentage points on Kaiti (−0.40 to 0.15) and −3.42 on Jason (−4.45 to −2.39). Against Moved the differences were −0.10 (−0.38 to 0.15) and −2.15 (−3.16 to −1.16). Each of the 10,000 bootstrap samples drew characters and kept all three matched runs together. These intervals describe the available characters for the fitted networks. They do not estimate uncertainty across new fonts or training runs.

The masked objective reduced its own loss as the target features changed. That improvement did not transfer to identification. Following the printed decision rule, only **604223-detached** is offered for use. The existing passage reader remains unchanged.

## Cost and verification

Each of the [nine fits](fits/) ran 12,288 AdamW updates of 256 paired observations on one RTX 4090 D. Across fits, 28,311,552 presentations took 1,227.27 seconds in update loops and 1,251.81 seconds inside the instrumented training phases. Whole-board counters rose by a total of 227.76 kJ across those phases. Preparation and scoring are separate. The largest recorded CUDA allocation was 552,397,824 bytes, excluding driver overhead. Training optimizes 374,464 parameters including 64,240 in an auxiliary head. A further 225,024 weights follow the moving average. Neither auxiliary component ships with the encoder.

[All scores](freeze.json) were committed by hash before the join. An [independent calculation](recount.json) repeated 131,584,000 inner products, the ranks and paired intervals. [CPU replay](serving.json) reproduced every selected address at full batch and one at a time on all 3,550 observations, including calibration. It recovered each original picture through its protected location. Rebuilding 4,096 reference vectors took 1.69 seconds on one core. They take 2 MiB beside 64 MiB of raw RGBA reference images and the 1,243,520-byte checkpoint. Median warm single-picture measurement and search took 1.10 ms on Kaiti and 1.02 ms on Jason. Source construction and delivery of the original picture are extra.

## Reproduction

The [data program](../../../../research/prepare_ilm_impressions.py) and [independent source check](../../../../research/check_ilm_impressions.py) record the original files and render settings. The [training code](../../../../research/train_ilm_impressions.py) accepts those two receipt digests, an objective and a seed. The [scoring program](../../../../research/emit_ilm_impressions.py) checks all nine terminal files before its source-only pass. [Grading](../../../../research/grade_ilm_impressions.py), [recount](../../../../research/recount_ilm_impressions.py) and [serving](../../../../research/verify_ilm_impressions.py) use the fixed outputs. The original fonts and image banks stay outside this repository. A user can replace the entire example alphabet and reproduce inference without access to the training collection.
