# Can a smaller page model still repair its own pictures?

The [large page painter](../../restoration/) lost 40 complete two-letter gaps and 47 four-letter gaps when the same pages were printed in a second type system. A much cheaper field of view is useful only if it still reads the neighbours and can return the missing ink. This comparison fixes the terminal [page pretraining](../pretraining.md) models before reading any restoration output from them. It reuses the diagnostic pages. It cannot give an independent estimate of generalization to new books.

## Test material and models

Retain both original printings of each of the 384 paragraphs and the original order of all eight gaps. The [roster](../../restoration/roster.json) has digest `fb76122f1f3c3beb8878b61744f8b39fa2477df384cd626efce6e2ef99175cd2`. Use the earlier [model output](../../restoration/freeze.json) with digest `bb60c6bdddec9dcb9f2d206dca3cdb0748bc0f64510806906a80ee0dcea6c8e7` and [grades](../../restoration/result.json) with digest `de5b7fa8be195ddef987a56fc491083745babfe83078998f81fad6ceee9fd948`. Preserve the original clocks. Use all three terminal paintings before question training. None receives the identity of any visible character.

| Field | SHA-256 of training receipt |
| --- | --- |
| shift | `77b04d81d43caecea0eedb7244c4bce177c816e0fa59e9e36536e2ba550e4406` |
| fixed | `d83d4a2a36beafc4e80e07450c5478fa8fde4f6ae4f9e9736e91a60213fb1898` |
| wide | `4ef0a57821d2b95445bdaf6ec0e992557ff482015d31dc98dbe826f0585668a5` |

The primary model shifts the boundaries of its four-glyph groups. Fixed boundaries and a wider network are controls. Replace the large page encoder and its learned visual descriptors with the trained thumbnail field and its fitted projection. Use the original frozen output canvas. Score ink only after saving the 16 × 16 renderings and passing them through the old independent readback head. Keep the optional name reader out of the image generator. Account for both separately and together.

## Controls and paired tests

Withhold all 16 characters at once. Reverse only visible cells, replace visible cells by white paper, and repeat with all cells visible. A new filling of the covered cells with arbitrary paint must have no effect. Return an editable anonymous page and require that its new ink matches the predicted sheet, all other cells are unchanged and both the framed image and EquiSymbol stream reproduce the page. Bind every output before scoring. No substitutions, adaptation, checkpoint selection or changes to the old scores.

Report exact hidden characters, complete gaps by length and complete paragraphs, visible characters and the rates of offering complete names and making errors at the previous score threshold of 0.8. Weight the eight gaps equally. Draw 10,000 paired resamples of whole paragraphs within each of the 12 collections using PCG64 seed 8122737. Compare each model with the original, and the shifted field with each smaller or wider control. Compare the shifted field with its own reversed and erased views. Quote central 95% intervals without a simultaneous coverage claim. Report the first gain and loss by roster index and gap number without reproducing private passages.

Require lower bounds above zero against reversal and erasure in each printing to credit contextual reading. Require the shifted field's lower bound against the large model to exceed −0.02 on each printing, with no more than a one percentage point increase in the conditional error rate on named complete gaps and no more than a five point drop in the offer rate. Otherwise keep the original as default and the new painter as an explicit research option. A visible-copy result alone cannot qualify a replacement.

## Time and memory

One CPU core, 5 GiB, zero swap, one hour per stage. Time actual image restoration without the optional interpreter or serialization of the whole edited page. After a warm-up on one separate visible probe time the two engines in alternating order on the first 16 paragraphs in both printings. Check each timed output against the earlier emitted ink. Include model loading, real parameter counts, model bytes and process peak separately. A speed estimate here concerns filling 16 positions in a paragraph, not generating an answer or training a language model.
