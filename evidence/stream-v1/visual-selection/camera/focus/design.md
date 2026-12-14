# Locating a quoted answer in a continuous image

The [pre-answer selector](../../attention/) uses the same visual measurements for a cropped letter as for a complete, centred glyph. The [line reader study](../../../reading-layer/crops/) exposed a substantial cost to doing this. In the first live extraction from the bilingual sample, the native model returned the right English pictures but read them as “a pICture Of eaCh Ietter”. Asked a Chinese question, it chose words in the English paragraph. These are observations on the demonstration, outside the comparison.

We will ask whether the **training distribution of a small reading layer** can make a trained language model point to the correct original cut. This is also a test of whether recovering some typed identities exactly helps when the passage is an image. All treatments keep the same visual features, pointer weights, language models and original image addresses.

## Inputs and interventions

Use the 172 MLQA families, two questions, two renderings and archived automatic cuts of the [camera evaluation](../). No new fitting on these pages. Test the two pre-answer readers independently. In each, record three decisions.

1. Use the original four-table layer, independently on the typed question in glyph form and on the ordered strip of original cuts.
2. Substitute the same-size [cut adaptation](../../../reading-layer/crops/cuts-fit.json) in both fields, using the same camera and reference directions.
3. Use the adaptation and assign a character with unit confidence wherever the original 32 × 32 pixels are an exact, reversible entry in the input alphabet and the character has a reading-table address. Require the entire image including its alpha channel to match. The rule is applied to both fields and does not consult a transcription. All other marks keep the visual estimate.

In all three conditions use the same [predicted line joins](../../../flow/) as in the local desk. Only synthetic line separators can be dropped. No rectified letter, word or sign may be dropped or replaced in the **visible source**. Keep a map to the original cut indices, even when the estimated spelling is wrong. Archive ordered images, input hashes, decisions and logits from both readers on both impressions before any new reference comparison. Log any failure as a miss.

## Question and decision

The unit is an article with both questions and both impressions together. Keep [the initial ink requirement](../plan.md) for each answer, including the stricter whole-ink check. The selected interval in the ordered strip must identify the same physical points as the interval between its first and last addresses on the original page. Report individual answers on clean and damaged impressions, both answers on a page, and unachievable answers. Include the older reading and dual conditions on the exact same requests. For each comparison use 10,000 paired article resamples per language with PCG64 seed 125398 restarted each time and percentile limits. Keep a separate table of recognised characters and timing. Do not infer independent confirmation from these repeated articles.

Primary contrast for each model is adaptation alone minus the original layer, with each article contributing the fraction of its four questions answered correctly by ink. Require positive lower limits in both languages for an improvement. Treat anchoring minus adaptation as a separate check, without selecting the better on this panel. To use adaptation for the corresponding *optional* full-page selector in the application, require that primary contrast and a nonnegative point difference from the older dual condition on both impressions of both languages, plus verified live edited and unedited input and original output. Require the same positive lower limits for anchoring minus adaptation to add anchoring on that route. Keep other readers available separately. No change to the default on the basis of these measurements.

Each emission may use a single RTX 4090 D, at most 19 GiB allocated, two CPU cores, 20 GiB RAM, zero swap and four hours. CPU preparation, checks and scoring may each use one CPU, 5 GiB, zero swap and two hours. Retain original question text, archive drawings, answers and reference masks privately.
