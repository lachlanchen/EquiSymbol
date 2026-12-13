# One character can have several shapes

The same detector can compare a sign with a learned direction and with the different ways people have drawn that character. This combination recovered **10,484 of 13,701** catalogue labels in a forced choice. It gained 764 labels and lost 534 against the earlier image classifier, a net 1.68 percentage points (paired 95% interval 1.14 to 2.24). These are additional analyses of an existing test collection. Some proposed historical transcriptions are disputed.

| Held drawing | Earlier classifier | One eye with variants | Drawings |
| --- | ---: | ---: | ---: |
| EVOBC | 6,802 | 6,915 | 9,220 |
| Hanziyuan | 1,711 | 1,820 | 2,514 |
| OBIMD | 1,741 | 1,749 | 1,967 |
| All | 10,254 | 10,484 | 13,701 |

## How much did the examples add?

The [earlier model](../../) and this method have different training histories. A closer control keeps the same [trained eye](../all.json) and all 12,480 candidate identities. The classifier directions alone scored 10,338. Adding examples changed 357 errors into correct readings and 211 correct readings into errors. The resulting difference was +1.07 points (0.71 to 1.43). Example directions alone gave 9,999 correct with a single centre and 10,122 with several. The bootstrap samples all drawings of a character together across 3,432 test identities.

We adapted the multiple-centre idea of [Qian et al.](https://openaccess.thecvf.com/content_ICCV_2019/papers/Qian_SoftTriple_Loss_Deep_Metric_Learning_Without_Triplet_Sampling_ICCV_2019_paper.pdf) to a fixed visual encoder. Spherical clustering of 249,524 historical training drawings yielded 31,038 directions. Each character has at most four. Their weights reflect their observed shares, so duplicating a centre and dividing its weight leaves the identity score unchanged. The [development comparison](fit.json) selected equal weights for the angular classifier score and the log of the average exponentiated similarity divided by 36. The printed directions contribute no candidate labels.

## What to show when the evidence is weak

The model keeps the original mark even when it offers a possible reading. The first rule labelled 6,897 drawings and got 6,762 right. Its 98.04% precision covers only 50.34% of the collection. The rule also suggested incorrect labels for 11 of the 272 drawings whose characters were absent from training. All 11 came from EVOBC. It missed the [decision criteria](design.md). A [separate calibration](support/) uses the script estimate and number of examples to reduce such mistakes.

On a workstation with the private trained weights, inventory and names, the following command writes the suggested reading or a reason for abstention alongside the original pixels and a one-cell glyph stream.

```bash
python -m radial.stream_variant_reader drawing.png --out-dir trial
python -m radial.stream_variant_reader trial/original.eqg --out-dir reopened
```

The [single-core check](reader.json) reproduced every top choice and acceptance decision from the original images. Median classification time was 14.66 ms with the model loaded, with 95% of calls finishing within 17.71 ms. The compact inventory occupies 3,270,768 bytes, the 1,387,433-parameter encoder 5,577,180 bytes and the labels 77,596 bytes. Unpacking the directions as double precision arrays takes 45,782,000 bytes. The first command check saw a tuple where JSON had a list for the box coordinates. After comparison in JSON form, both input formats reproduced the first accepted, uncertain and outside-category readings.

[Design](design.md) · [Saved decisions](freeze.json) · [Paired comparisons](result.json) · [Independent recount](recount.json) · [Interactive reading](../lookup/)
