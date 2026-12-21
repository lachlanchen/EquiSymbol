# Can the same small reader quote an answer in unfamiliar type?

[Observed failure](../visible-answer/) · [Earlier controls](../visible-answer/controls.md) · [Addresses](inputs.json)

The reader of completed replies delivered the right short answer on both photographs of 256 of 336 questions under Choice. Reprinting exactly those replies reduced the total to 187. In English arithmetic alone the total fell from 79 to 32. The underlying reasoning had not changed. We test whether training the small projection across typefaces is enough to preserve an answer. The earlier writer, input camera and 1,344 separate replies stay fixed. All questions have been studied. The new material concerns the appearance of the output, not a new cohort of problems.

## Matched training

Use the same 2,573 teaching replies with at least one legitimate answer and the same intervals as in the original comparison. Require the same ordering digest, original pixels and native completion. For each of 20 epochs show each teaching reply once in the earlier order of length-sorted batches, shuffling those batches afresh in each epoch exactly as before. The weight initialisation, AdamW, clipping, tuning constants and 1,620 updates stay fixed. Learn the very same 25,858 parameters, so every released state fits the original reader.

* **Original** is the measured state trained on the original type.
* **Prints** minimises the same negative log probability of all valid intervals. In each block of five epochs show every reply once in each of five presentations using a digest of its teaching index to choose the phase. The five are the original, DejaVu Sans at 23 pixels, Liberation Serif Bold at 26, Liberation Mono Italic at 20 and DejaVu Sans Condensed Bold at 28. Use Arphic Uming, Noto Sans CJK SC Medium, Arphic GBSN and HanaMinA respectively for missing glyphs in the four new prints.
* **Predict** sees the same examples in the same order as Prints. Also predict the original reader's frozen last hidden vector at every glyph of the original reply. Add half the mean squared error across the 32 coordinates and the unpadded positions of each reply, averaged equally over replies. This is direct prediction under a change of type. The target is available because every version of a teaching reply has the same sequence of positions. The teaching reader does not run at inference. Count its preparation time separately.

Supply one mark per original scalar, including blanks. Preserve all nonblank ink without changing aspect. Centre each mask on white in a 32 by 32 square. Keep unresolved cells white and count them. The shape reader sees no codes. Text is required by the compositor for these controlled changes in appearance. The learned interval selects original cells, never a new typesetting of the selected answer.

## Comparison after fitting

Require both states committed by hash before reading these replies for this comparison. For each of the 1,344 utterances use five appearances.

1. The original anonymous glyph stream.
2. The exact Noto Serif CJK SC 24-pixel challenge used for diagnosis.
3. **Mono**, Ubuntu Mono Bold at 22 pixels with Arphic UKai for missing characters.
4. **Slanted**, Lato Italic at 27 pixels with Arphic GKai for missing characters.
5. **Mixed**, the preceding two new faces alternated by position on the same line. Move each mark by at most one pixel in each direction according to a fixed three-cell cycle. Encode the resulting cell as an ordinary grayscale JPEG at quality 55, decode it and supply those pixels.

The latter three views are additional tests. Do not fit on any of them. They share content with the first two. They test transfer between typefaces and distortions with known cuts, excluding segmentation error. Read every mark through the same visual sampler and projection code. Store all original and quoted image streams and decisions privately and bind them in a joint digest before any reference read. Reproduce the original and serif control totals. Keep all truncations, wrong and empty outcomes. Credit a question only when both photographs gave a valid completed reply, the quotation is an accepted short answer and its endpoints after trimming whitespace correspond to a legitimate occurrence. Keep Photo and Choice separate. Always report the parser that had access to the writer's digital spelling as a comparator and distinguish that input.

For each input policy and collection show individual views, gains, losses and success on **all three new views and both photographs** for each question. Resample questions within each collection using 10,000 paired percentile draws from PCG64 seed 1200409. Also report the balanced mean of the three collections, with the same weight on each, using independent draws between collections. Use Choice for each of these decisions.

* A reader transfers to new prints if the lower limit for its all-three difference from Original is positive in the balanced comparison, and the lower limit on the original stream is greater than minus three percentage points in every collection. This margin is a practical tolerance for losing the ability to quote an answer already delivered.
* Predicting hidden states confers an advantage only if the lower limit against Prints is positive on the balanced all-three endpoint and Predict itself transfers. Show differences by collection for both comparisons.
* Offer Prints as a separate loadable state if it transfers. Prefer Predict only if it both transfers and beats Prints by the registered test. Otherwise retain the previous reader. No action changes the choice of source view or what the original writer says.

One pinned CPU, 8 GiB maximum, zero swap and one hour per stage. No image encoder, language training or generation. Publish aggregate records, not private reply strings. These tests cannot establish that the writer solved a new question.
