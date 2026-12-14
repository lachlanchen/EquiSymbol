# When different drawings read as the same letter

In the [page writer’s](../) translation test, 254 of 256 answers contained a stretch of at least 16 identical character predictions. **No sequence of exact pictures met the same repetition criterion.** Counting repetitions in the interpreted text alone would therefore miss a distinction between the drawing and its reading.

[Analysis plan](protocol.md) · [Results](result.json) · [Recount code](../../../../../research/check_stream_translation_drift.py) · [Original assessment](../generation/ordinary-results.json)

## Reading a repetition

We recovered the original visible response from the drawing sheet and the source addresses, checked its fingerprint, and reproduced each original score. The test detects at least four repeats of a unit 1–16 cells long, covering at least 16 cells. It uses all character predictions, including those the interface would decline to name. Pixel identity requires identical width, height and RGBA values. Each row below covers 64 held translations. English and Chinese identify the target language. The final two columns give mean sentence chrF2 on the original response and on the prefix with privileged access to reference length.

| Language / source | Ended | Repeated names | Repetition at end | Repeated ink | Drawings below 0.8 | Complete output | Given length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| en/flores | 1 | 63 | 40 | 0 | 12,026 / 12,105 | 0.0176 | 0.0175 |
| en/opus | 1 | 63 | 44 | 0 | 11,919 / 12,143 | 0.0360 | 0.0392 |
| zh/flores | 0 | 64 | 41 | 0 | 12,285 / 12,287 | 0.0032 | 0.0054 |
| zh/opus | 0 | 64 | 35 | 0 | 12,280 / 12,286 | 0.0038 | 0.0076 |

Only two replies reached a natural end. The [native assistant](../../../assistant/) ended 255. Neither those 256 assistant replies nor the references met the same repetition rule. Among the 254 affected visual replies, the earliest run always had period one. On average across all 256, 76.8% of output positions still lay ahead when the first run became detectable. In the 254 replies of at least 96 cells, the fraction of distinct four-character windows fell from 42.8% in the first 48 positions to 16.0% in the last 48. The corresponding proportions for exact pictures were both 100%. Very small intensity changes can make two visually similar drawings distinct.

## Could a different stop rescue the content?

The full answers scored 0.0152 against their own references and 0.0088 against the next reference in the same language and source. The paired difference was 0.0063 (95% interval 0.0038–0.0097). Restricting the response to the reference's character count added only 0.0023 (0.0013–0.0033). Cutting before the first detected repetition added 0.0017 (0.0006–0.0028). Intervals resample 128 matched units across the two translation directions. The [full table](result.json) includes lengths 24, 48 and 96 and all four separate collections. Neither diagnostic changed an answer or earned a new stop.

The readback score fell below 0.8 on 48,510 of 48,821 drawn cells. A further ten actions were other operations, including stops. The largest reply contained 203 cells under a limit of 192 **actions**, since an address can return several pictures. This evidence motivates a model in which the training loss distinguishes visual alternatives **before** drawing. It does not show that written translation is solved inside the model, or that replacing the readout alone can recover it. The [print feedback comparison](../feedback/design.md) changes what pictures go back into the original decoder. It leaves learning unchanged.

This retrospective diagnostic reused the original grades and included no new language tests. It used one CPU core, a peak of 657 MiB in the process group, zero swap and no model inference. Detailed response sequences remain private.
