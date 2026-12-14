# Reading a missing character through a picture

The model paints a 16 × 16 stamp at a specified gap. A separate classifier receives only that stamp and can offer a name. Saving the stamps, reopening them and changing their order preserved every readout in a single-card replay. **The name can be much easier to recover than the shape.** On 28,334 hidden CJK ideographs, the trained classifier recovered 5,918 names. Matching the same stamps to the closest training image recovered only 663. This distinction matters when the reader needs an actual drawing.

[Model](../../../radial/stream_visual_encoder.py) · [Training rule](method.md) · [Curve](curve.json) · [Training record](fit.json) · [Replay design](ink-replay.md) · [Replay results](ink-replay.json) · [Pixel distance certificate](distances.md)

## What the model sees

The [source register](source.json) covers 9,258,002 documents across 13 collections. The [conversion](preparation.md) expands them to 14,692,328,578 character positions. A 908,352-parameter frozen eye and a direct view of the ink provide 384 measurements per position. Training caches them for repeated shapes. The bidirectional encoder receives the observations and structural flags. Consecutive groups of four share an attention position. Each original position still has its own prediction. The predictor learned from the images, clean reference stamps and their character identities. No pretrained language model supplied its representations.

The [encoder, painter and readout](budget.md) have 38,059,392, 262,912 and 460,117 parameters respectively. Including the frozen eye gives **39,690,773**. An image-only run can leave out the last 460,117. The output law factors into 181, 96 and 64 alternatives at each stamp. The neutral law is uniform over Unicode scalars. The price of the small classifier is an independence assumption on three digits. Scalar coverage also includes reversible placeholders for characters without a face. Such a placeholder carries an address but gives no evidence of the historical shape.

## Results on the fixed development windows

The first and final checkpoints used the same 771 windows. Bits are per hidden scalar, summed across the three classifier decisions. Ink error is the final mean squared deviation in normalized intensities. Each window includes both visible input and masked positions. Document boundaries and padding have no character targets.

| Collection | Exact hidden | Rate | Initial bits | Final bits | Ink error |
| --- | ---: | ---: | ---: | ---: | ---: |
| early-books | 79/392 | 20.2% | 20.214 | 11.455 | 0.02978 |
| minimind | 3,076/9,166 | 33.6% | 20.201 | 8.278 | 0.03057 |
| wikipedia-en | 6,675/9,182 | 72.7% | 19.955 | 1.473 | 0.00701 |
| wikipedia-zh | 3,070/9,188 | 33.4% | 20.164 | 8.300 | 0.02928 |
| cosmopedia | 7,103/9,213 | 77.1% | 19.964 | 1.195 | 0.00571 |
| csg | 2,196/9,210 | 23.8% | 20.256 | 10.053 | 0.03643 |
| fineweb | 5,684/9,216 | 61.7% | 19.973 | 2.073 | 0.00920 |
| stories | 8,405/9,197 | 91.4% | 19.984 | 0.450 | 0.00262 |
| library | 6,321/8,934 | 70.8% | 19.946 | 2.133 | 0.00850 |
| finemath | 6,799/9,195 | 73.9% | 19.961 | 1.521 | 0.00714 |
| more-wiki | 6,375/9,207 | 69.2% | 19.961 | 1.688 | 0.00755 |
| more-csg | 2,180/9,210 | 23.7% | 20.262 | 10.165 | 0.03654 |
| textbooks | 6,700/9,215 | 72.7% | 19.950 | 1.433 | 0.00678 |
| Pooled | 64,663/110,525 | 58.5% | 20.049 | 4.093 | 0.01568 |

Pooled ink error began at 0.05316. On visible probes the classifier recovered 18,317/18,403. When supplied the actual reference stamp it recovered 128,481/128,928 across both conditions. The final update was selected in advance. The same windows served for monitoring. Repeated text, common words and highly predictable punctuation all contribute. Only two hidden occurrences had character codes absent from training, and both were missed. The experiment supplies no reliable estimate of unknown-character accuracy.

### Is the page used?

Erasing visible observations while preserving gap and boundary positions left 624 hidden names correct. Reversing visible observations left 3,731. Retaining their order improved accuracy by 57.94 percentage points against erasure (paired 95% interval 56.67 to 59.16) and 55.13 against reversal (53.93 to 56.30). These intervals resample windows within collection. Neighbouring windows may share a document. The result shows context dependence on a restoration problem with known positions and lengths. The [paragraph test](restoration/protocol.md) and [question test](questions/design.md) ask separate questions.

### Can an observer read the drawing?

| Observer or change | Hidden, all | Hidden, ideographs | Visible, ideographs |
| --- | ---: | ---: | ---: |
| Trained readout, original PNG | 64,663 | 5,918 | 4,555 |
| Readout, 16 grey levels | 63,342 | 5,645 | 4,530 |
| Readout, black and white | 44,473 | 216 | 1,008 |
| Readout, all white | 11,817 | 0 | 0 |
| Nearest reference image | 52,528 | 663 | 3,173 |
| Positions | 110,525 | 28,334 | 4,607 |

[Replay on one GPU](../../../research/replay_stream_page_ink.py) reproduced the final counts from both training boards. The file round trip preserved all 129,528 scored and unscored slot decisions and scores, including after inverse permutation. The table uses only the 128,928 valid positions. The reference dictionary has 48,568 entries and 48,348 distinct 16 × 16 pictures. Ties go to the smallest scalar. Just 660 hidden ideographs were correct under both observers. No hidden drawing exactly equalled the clean target byte for byte. A human reader might use other cues, so both automated tests fall short of human legibility evidence.

A worst-case test considers every byte image with the same 16-level rounding. Of one hidden and one visible stamp per window, 395/771 hidden and 649/771 visible nearest-image decisions were stable throughout the rounding box. Only 368 and 634 were both stable and correct. This test concerns the distance rule alone.

## Training cost and use

A single [training run](../../../research/train_stream_pages.py) on two RTX 4090 D cards completed 174,592 updates, 17,163,091,968 scheduled positions including padding, and 3,213,580,444 valid hidden targets. Training steps took 12,680.8 seconds, about 1.35 million scheduled positions per second. The recorded interval including checks was 12,798.9 seconds. Peak framework allocation was 4.98 GiB per card. Board counters advanced by 2.050 kWh in total. Those counters include other board activity and exclude host power. The [one-card measurements](preflight-1-64.json) cover throughput and memory, with no separate full fit.

With the local checkpoint whose SHA-256 starts with `12e7c4a5`, the [command](../../../radial/fill_glyphs.py) can render a page and read a returned sheet independently.

```bash
python -m radial.fill_glyphs --text '春眠不觉□，处处闻啼鸟。' --marker □ --pictures-only --output /tmp/page-fill
python -m radial.fill_glyphs --read-sheet /tmp/page-fill/ink.png --output /tmp/page-reading
```

Use a new output directory per call. The first command returns the stamp and a page with the unmasked pictures preserved. The second accepts a saved or edited stamp sheet. A name can change after a single edit. The measured checkpoint and private source books remain on the training host.
