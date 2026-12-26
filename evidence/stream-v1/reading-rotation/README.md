# Two directions suffice for some reading tasks

[Plane](../../../models/glyph-stream/reading-rotation/) fitted two directions in each of ten blocks, or 81,920 numbers across the reader. Ink fitted 12,124,160. Both readers answered both questions about 100 of 256 printed passages and 45 of 64 book entries. They succeeded on different passages. The smaller update loses accuracy in other tasks. We keep both available for study and leave the default unchanged.

## Reading performance

Each reader saw the same 13,271 requests. The [course](protocol.md) preceded both fits and the complete Gain scores. These are established tests that informed the design. The intervals account for paired sampling of the units on these panels. They omit fit-to-fit variation, earlier comparisons and any exposure during pretraining.

| Reader | TextVQA print (%) | Type (%) | English /128 | Chinese /128 | Both /256 | Books /64 | En→Zh | Zh→En |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 75.12 | 83.40 | 21 | 2 | 23 | 25 | .3837 | .5191 |
| Ink | 77.52 | 82.38 | 68 | 32 | 100 | 45 | .3850 | .4790 |
| Gain | **78.10** | **83.54** | 52 | 15 | 67 | 29 | .3776 | **.5245** |
| Plane | 77.11 | 82.60 | 69 | 31 | **100** | **45** | .3819 | .4831 |
| Tile | 77.02 | 82.93 | 69 | 25 | 94 | 37 | .3752 | .5085 |

Print and type score the same 5,000 TextVQA questions by consensus. The English and Chinese columns require both questions on one passage to be correct. For books we require the two exact answers for the same entry. The last two columns give WMT22 character F scores (chrF2). The [results](result.json) include the component collections, per-view scores, gains, losses, stop conditions and paired intervals from 10,000 draws.

| Paired difference in percentage points | Printed question [95% interval] | Both passage answers [95% interval] |
| --- | ---: | ---: |
| Plane − Tile | +0.09 [−0.46, +0.65] | +2.34 [−1.56, +6.25] |
| Plane − Original | +1.99 [+1.24, +2.76] | +30.08 [+23.83, +36.33] |
| Tile − Original | +1.90 [+1.15, +2.66] | +27.73 [+21.88, +33.59] |
| Plane − Gain | −0.99 [−1.58, −0.38] | +12.89 [+7.81, +17.97] |
| Tile − Gain | −1.08 [−1.63, −0.56] | +10.55 [+6.25, +15.23] |
| Plane − Ink | −0.41 [−0.89, +0.07] | 0.00 [−3.52, +3.52] |
| Tile − Ink | −0.50 [−1.05, +0.04] | −2.34 [−6.25, +1.56] |

Plane gained 16 passage pairs and lost 10 compared with Tile. Against Ink, Plane gained 10 and lost 10. Neither geometry wins the two comparisons in the first row. Both exceed Original in this test, and both trail Gain on printed photographs. With the passages exchanged, neither rotation completed a single pair. Typed passages gave 99 complete pairs for Plane and 92 for Tile.

The [replacement rule](../reading-gain/protocol.md) also protects typing and translation. The lower limits against Original on typed photographs are −1.39 points for Plane and −1.02 for Tile, below the −1 point requirement. On translation into Chinese and into English the corresponding lower limits are −.0247 and −.0530 for Plane, −.0291 and −.0234 for Tile, against a tolerance of .02. Tile also misses the printed photograph and passage margins against Ink.

On science questions, Plane answered 20 correctly on validation and 22 on test. Tile answered 20 and 21. With the images exchanged those counts fell to 13 and 17 for Plane and 12 and 17 for Tile. On charts both rotations answered 14 and 18 with the correct charts. With replacement charts, Plane answered 3 and 1 and Tile 2 and 1. Each set in each split contains 24 questions.

## What survives the rotation?

Each rotation preserves real-valued distances between activations at its two sites per block. It changes how those activations project onto the next layer. [The calculation and checked identities](theory.md) exploit the fact that only a two-dimensional component can change under Plane. We inspected 64 rows per site on 64 training positions. Of 81,920 projection signs, 79,494 survived. Including rounding, the two-dimensional bound certified 74,256. The ambient norm certified just 3,679. For Tile the ambient norm certified 11 of the 78,482 preserved signs. These checks concern the particular projections at a local site. Later activations and responses remain free to change.

## Reproduction and costs

Both fits used the same 2,048 updates on 32,768 requests, including 589,192 answer positions. [Shared preparation](../ink-prediction/prefix.json) took 3,915 s and 1,108 kJ. The [first Plane attempt](first-update.md) stopped during its reproducibility check. Both fits used the corrected deterministic product. Each deployment replay checked 384 positions after removal and restoration.

| Single RTX 4090 D | Fit s | Board kJ | All responses s | Board kJ | Caps |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Plane](fit-plane.json) · [replay](replay-plane.json) · [generation](write-plane.json) | 1,875 | 516 | 2,833 | 782 | 8 |
| [Tile](fit-tile.json) · [replay](replay-tile.json) · [generation](write-tile.json) | 1,984 | 540 | 2,884 | 789 | 8 |

The shared backbone contains 8,767,123,696 parameters. Each update stores 327,768 bytes. Inference expands the parameters into 655,360 bytes for Plane and 2,621,440 for Tile. Peak allocated GPU memory was 16.34 GiB during fitting and 17.54 GiB for generation. Energy covers the GPU board during each measured run. The 148-fold saving applies to the number of fitted coordinates against Ink. The image reader, the frozen language model and the writing steps still run.

The [response record](sealed.json) binds both sets of 13,271 new outputs before scoring. The [second calculation](recount.json) covers the 66,355 responses across all five readers. Original data, responses and assessment inputs stay private where required. See the [model card](../../../models/glyph-stream/reading-rotation/) for commands, update hashes and the [implementation](../../../research/reading_rotation/).
