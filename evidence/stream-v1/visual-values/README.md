# What did the question pick out in the picture?

[Study design](protocol.md) · [Mathematical test](theory.md) · [17 Lean results](proof.json) · [Source and weights](../../../models/glyph-stream/visual-values/) · [All outcomes](result.json) · [Recount](recount.json)

The same printed article can answer several questions. An attention head that gives all its patches the same weight cannot distinguish two requests through a change in the spatial distribution of values alone. We fitted **Detail** to exploit those spatial differences and **Level** to allow any change in visual values. Detail completed both answers on 88 of 256 passages. Level did so on 81. The interval for the difference included zero.

| Reader | Printed question | Typed question | English pairs /128 | Chinese pairs /128 | Book pairs /64 | En to Zh | Zh to En |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 75.118 | 83.400 | 21 | 2 | 25 | .3837 | .5191 |
| Ink | 77.522 | 82.384 | 68 | 32 | 45 | .3849 | .4790 |
| Level | 77.138 | 83.110 | 61 | 20 | 36 | .3691 | .4870 |
| Detail | 77.306 | 82.974 | 67 | 21 | 35 | .3742 | .4944 |

The first two columns report TextVQA credit in per cent over the same 5,000 requests. Both present the original scene. The first shows the question as a second picture. The next three columns count sources on which **both** requests received complete exact answers through the visible output path. The last two are WMT22 character F scores. All four readers see the same material, which has been used in earlier comparisons. No conclusion about fresh articles follows.

| Difference in percentage points | Printed question, 95% interval | Passage pairs, 95% interval |
| --- | ---: | ---: |
| Detail minus Original | +2.19 [1.45, 2.93] | +25.39 [19.53, 31.25] |
| Level minus Original | +2.02 [1.26, 2.81] | +22.66 [16.80, 28.52] |
| Detail minus Level | +0.17 [−0.39, 0.72] | +2.73 [−0.78, 6.25] |
| Detail minus Ink | −0.22 [−0.78, 0.37] | −4.69 [−8.59, −0.78] |

Shared resampling used 10,000 draws by photograph or passage. Exchanging passages left Level with 5/512 individual answers and Detail with 6/512. Neither completed a pair. Both missed three of the nine previously specified requirements. The lower endpoints for translation in both directions were below −.02 against Original, and for passage pairs below −.06 against Ink. Neither led the other on both primary measures with positive lower bounds. Ink remains preferable for the earlier evidence task. The original weights remain the default for general questions.

## What the visual update can affect

Each of the last ten blocks changes only the attention values corresponding to image patches. For Detail we subtract the mean within each contiguous picture. A text-only input receives exactly the old computation. A typed question about a photograph can still receive a different answer because the photograph itself changed the values. The cached picture continues to influence tokens long after reading.

The [Level](replay-level.json) and [Detail](replay-detail.json) checks covered 8,320 combinations of image, head and layer apiece. For Detail the maximum norm of the mean update over a picture was 5.42 × 10⁻¹⁵ in a double precision calculation, 4.05 × 10⁻⁶ in the float32 calculation and .02013 in the stored change after adding to bfloat16. Level's last figure was 87.79. At each site the measured direct response remained within the local bound including rounding. Subsequent changes in attention and the final decision lie outside this bound.

## Resources

One 24 GiB RTX 4090 D ran each job with one host core and zero job swap. Both use Qwen3-VL-8B-Instruct with 8,767,123,696 frozen parameters. Each fits 6,553,600 coefficients and stores a 26,216,128-byte update. Each saw all 32,768 requests, 56,996 pictures, 11,492,900 patches and 589,192 supervised actions in 2,048 updates. These are matched terminal fits with the same [visual training course and cached prefix](../ink-prediction/).

| Run | Wall seconds | Whole board kJ | Peak allocated GiB | Decisions | Capped replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Level fit](fit-level.json) | 1,809.4 | 497.5 | 16.34 | 589,192 | — |
| [Detail fit](fit-detail.json) | 1,813.1 | 499.1 | 16.34 | 589,192 | — |
| [Level writing](write-level.json) | 2,820.1 | 784.8 | 17.56 | 82,061 | 6 |
| [Detail writing](write-detail.json) | 2,842.8 | 784.1 | 17.56 | 82,344 | 6 |

[Verified outputs](sealed.json) include every cap and all 26,542 additional replies. These intervals cover the individual GPU stages. The board counter includes other activity on that board and excludes the host. Earlier pretraining, [shared preparation and teacher computation](../ink-prediction/prefix.json) (3,915 seconds for the cached prefix), [preflight](trial.json), verification and review cost extra. Answer lengths differ, so these measurements cannot establish a per-symbol speed advantage.
