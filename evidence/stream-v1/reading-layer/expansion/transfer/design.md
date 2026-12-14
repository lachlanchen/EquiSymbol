# How much reading survives direct projection from ink?

[Selection rule](../design.md) · [Chosen state](../score.json) · [Earlier native predictions](../../transfer/)

The shared readout saved 5,481 token edits compared with the ordinary readout. It still got the number of tokens wrong on 6,102 of 15,554 development strips. A single early error can affect every subsequent action. We will therefore test the frozen reader with the original autoregressive language model.

## Inputs and predictions

Use the authenticated 172 paired articles and 256 translations from [the previous study](../../transfer/inputs.json). Retain the previous cases, questions, donors, references, splits and physical packets, including missing images. These development sources have already contributed to several comparisons. No development question, reference or predicted answer may enter a parameter update.

The tied readout won the [independently recounted comparison](../verification.json). Use its terminal state alone. Pass the same unlabelled physical cells to the camera in reading order. Break each field into successive strips of at most 192 cells with the original positional origin per strip. Retain the predicted count at each position, even zero. No spelling reference, previous reading, recognition dictionary or target length enters the visual computation.

1. **Hard** uses the native embedding at the most likely legal content address of each surviving slot.
2. **Mean** uses the full posterior average of those embeddings in single precision, with no temperature change or extra normalization. It shares only the count and the embedding table with the hard decision. It has no hard token dependency at visual positions.
3. **Segmented typed** separately tokenizes the original passage, newline and remainder or the translation instruction, newline and source. It checks the effect of independent field boundaries. Keep role framing, prompt text, native decoder, 1,024-position limit, left truncation and caps of 48 and 192 actions from the original study. Also report the previous contiguous typed answers.
4. Repeat hard and mean with a same-language alternative source and the same question. For reading also test both fields printed and both original clean and damaged page cuts with the question typed. For separated print use the intact supplied physical rectangles without invoking the page cutter.

Feed back the predicted glyph actions through the physical alphabet and balanced address codec before the next generated step. Preserve terminal actions, answer bytes, output packets and picture hashes. All replies are greedy. Disable wire constraints and any correction. Freeze all conditions together before opening the references. Explicitly verify the previous four-table release, including ordinary print and its camera variants. Authenticated model states and measurements remain local. Publish counts and aggregate contrasts.

## Decision

For each of hard and mean, use the [existing rule](../design.md) separately. In each language require at most three fewer fully correct two-question articles than the four-table reader and no more than .02 lower mean translation chrF2. Also require strictly more complete articles and strictly higher mean chrF2 than its own exchanged control. Count exact answers only with valid UTF-8 and a natural stop. Report paired 95% percentile intervals (10,000 draws, PCG64 seed 112734), resampling articles for reading and parallel units for translation. Report diagnostic edit costs against the isolated source encodings and separate spellings accepted by the reader from fully correct articles. There is no claim of statistical equivalence. Prefer hard if both qualify for an optional interface. Preserve the existing default. If neither qualifies, test visual boundaries independently from code identity before training a successor.

One GPU at a time. Bound the joint run by 21 GiB allocated on one 4090 D, 20 GiB host memory and three hours. Recount on one CPU with at most 5 GiB. No swap.
