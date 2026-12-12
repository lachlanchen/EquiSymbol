# Composite photographs for open glyphs

All 68 numbered photographs in the [source manifest](sources.json) were available from the [Cuneiform Digital Library Initiative](https://cdli.earth/). The original annotations come from [Dencker et al.](https://doi.org/10.1371/journal.pone.0243039) at [revision 77d8e034](https://github.com/CompVis/cuneiform-sign-detection-dataset/tree/77d8e034861012fa55ba2a1d1a748b3b94ef9a37). Of 4,663 training and 3,446 test signs with numerical labels 1–240, 3,255 and 2,900 had a matching six-digit CDLI P-number. The remaining records lack this form of address. The [source rule](../open-glyph-plan.md) applies before prediction.

| Partition | Tablets | Numbered signs |
|---|---:|---:|
| Training | 31 | 3,080 |
| Development | 7 | 175 |
| Reserved test | 30 | 2,900 |

All retained annotations fit the dimensions of their respective photographs. All test centres lie inside the 51 annotated views. The 214 training signs without a segment use their individual annotated rectangles. They count towards the area inventory in the receipt. The unit of sampling is the whole tablet. The inputs are unmarked images. No photos or crops are redistributed. Use is subject to the [CDLI terms](https://cdli.earth/terms-of-use) and restricted here to local noncommercial research.

[Source and split construction](../../../research/stream_tablets.py) · [Visual interface](../../../radial/stream_folio.py)

## A sign can be returned before its name is known

We tested the photographic input separately from classification. An output crop is an ordered address into original pixels. The [transport test](study/visual.json) includes frames with supplied and automatic locations, exchanged order and ordinary visual marks outside the label bank. This preserves what the sensor captured. It does not establish that a boundary is correct or a sign has been deciphered.

### Learning to find a sign

The [registered localization comparison](localization.md) tested 4,096 updates per condition per seed. The native detector has 1,007,254 parameters. In two of the three conditions, training also used features from the visual encoder of Qwen3-VL-2B. Its language decoder supplied no labels. The feature head and the teacher were discarded for serving.

| Seed | Location loss | Plus aligned visual teacher | Plus shuffled features |
|---|---:|---:|---:|
| 713 | 0.7665 | 0.7514 | 0.7065 |
| 1,327 | 0.7533 | 0.7397 | 0.7395 |

Entries are pooled localization F1 at IoU 0.50, using one-to-one matches in annotated views. The aligned loss **hurt** relative to location loss alone by 1.43 percentage points on average, with a whole-tablet interval of −2.56 to −0.56. It beat shuffled features by 2.25 points (1.57 to 3.04). These statements refer to one transfer objective and the two seeds. They say little about the use of the full partner on a novel script. [The development choice](study/fit.json) was seed 1,327 with shuffled supervision, retained throughout despite its lower test F1. It gained 71.77 points (67.53 to 75.82) over exchanging the input photograph. [Measurements and controls](study/result.json).

The locator also mistook all 33 Ayto pages and two typeset pages for suitable inputs. We trained a separate [190-parameter whole-image classifier](material/plan.md) ahead of the detector. The combined system [admitted](material/result.json) 29/30 original photos and 32/32 further tablet photos. It rejected all 753 original and 842 additional negative inputs. The new photos test routing only. They have no location or reading score here.

### Does context change the identity?

The [reading model](reading/fit.json) learns optical evidence over 190 sign labels. It uses 874,160 trainable parameters. The [sequence prior](reading/factorization.md) uses 165,176 adjacent pairs from 1,979 separate tablets under the [corrected inclusion rule](reading/status.md). We report a position's marginal mode. Same-line order comes from the geometry of the proposals. We did not use target locations, readings or neighbours to order the model input. [Source ledger](reading/source.json) · [Reading plan](reading/plan.md) · [Paired results](reading/result.json).

| Input | Optical | With neighbour order | Other tablet's neighbours | Reversed | Undirected |
|---|---:|---:|---:|---:|---:|
| Full photographs | 1,081 | **1,133** | 1,026 | 1,035 | 1,107 |
| Supplied rectangles | 1,600 | **1,698** | 1,508 | 1,516 | 1,658 |

Each denominator is 2,900. There were 2,943 automatic proposals, of which 656 were outside annotated views and 1,918 matched targets. The full-photo score requires both location and the right numerical class. This is **39.1%** with context (59.1% conditional on a match). Context gained 106 sites and lost 54 against optical evidence alone, a gain of 1.79 percentage points (95% interval 1.14 to 2.47). Forty-three targets have no class in training. The new material check defers a photo with 12 labels. This leaves all 1,133 successes intact, with deferrals still in the denominator.

### Deployment check

The [workstation camera](../../../radial/stream_tablet_camera.py) returned the same label for every one of 2,941 fixed input regions. Starting again from the photographs on one CPU, it returned **2,942** regions. The first strict equality check failed. The [matched replay](material/replay.json) linked all 2,941 reference regions, 2,914 with the same coordinates and 2,940 with the same sign. Of the 29 returned images, 16 retained the entire input fingerprint and 27 retained the complete exemplar sequence. Median time was 6.39 seconds for localization and 0.203 seconds for reading. The [fresh CPU recount](material/cpu.json) gave 1,133/2,900 with 1,917 matches. Equal totals obscure individual differences. The recorded replay file is available at [0f4c8f2](https://github.com/lachlanchen/EquiSymbol/blob/0f4c8f2/research/check_stream_tablet_camera.py). Only the position of a module constant relative to imports changed afterwards.
