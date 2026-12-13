# Read from a single image and keep the original cuts

[Reading a passage](../design.md) · [Input images](../../capture/) · [Layout and line reading](../../inline/)

A passage made up of pre-separated glyphs supplies the correct segmentation. A person typically supplies one photograph. Even when the camera identifies a letter, replacing the photograph by a typeface would discard what a reader might want to study. This test requires a question to be answered with the actual visual region. Neither the crop nor the character recognition should need a manual correction.

## Same content, changed observation

Use all 172 articles from the new partition in the [source selection](../panel.json), the original two questions per article, and the same held print font. This is an additional test of image formation on the same items. It cannot supply an independent replication of that panel. Register the transforms before evaluating the first fitted selectors. Keep the questions typed and create two continuous page images of each paragraph. Do not include cell borders, machine-readable identifiers, location labels, embedded text, text boxes or the question in the image.

* Typeset Noto Serif CJK SC regular at 28 pixels on white with individual advances, wrapping greedily every 924 pixels or earlier at a space. Use a 43-pixel baseline interval, 24-pixel margins and no imposed character grid. Keep the original character order. Each whitespace character has no reference ink. Line breaks, spaces and tabs have no contribution to the accuracy criterion.
* To the second image apply a horizontal illumination gradient, a small Gaussian blur, independent normal noise from a seed fixed by the source image and JPEG compression at quality 70. Keep the geometry. This measures sensitivity to known disturbances. It does not establish handheld-camera or curved-paper performance.

Save the original images before model calls. Withhold all layout records, strings, ground-truth character bounds and all answer references from the camera and selector. The implementation may use only a whole image byte string plus the typed question and the fitted models, without language tags. All original paragraphs and model outputs remain private. Cite the original MLQA addresses by the family hashes already supplied.

## Selection

Use the original learned layout, orientation, CTC line reading and valley cuts in the native camera. Use the frozen joint reader from the passage experiment, the same length band and the maximum individual interval. All three conditions read the same cells. For each cell predicted to be one letter, the proposed spelling is provisional. Reconstruct the answer from the original cell sequence under every condition, including proposals whose character was wrong or absent from the writing system. A retyped answer can be examined separately but is not a physical hit.

1. **Original.** Use the bare image sequence. Only original canonical shapes have a known lexical identity.
2. **Reading.** Make a working copy. Represent a predicted letter by the canonical glyph at its position when the alphabet can write it. Otherwise use its raw shape.
3. **Dual.** Keep the same provisional text features and match flags as the reading view. Feed the visible branch the measured ink vector at the same position, including for provisional letters. All hidden visual activations use the same parameters. The original and reading views distinguish access to letter identities from the effect of keeping the actual source intensities.

Keep the clean and damaged images and both questions in all denominators. An unsupported image, oversize prompt, lost location or missing output counts as a miss. Record the raw cuts and proposed letters and check the EquiSymbol address, packet, every rectangle's relation to the observed plane and every returned colour and alpha channel. Do not use OCR confidence, the reference or another model to pick an answer. No second attempt on evaluation images. Keep the same protocol even if the published primary passage comparison fails.

## Visual criterion

Measure complete recovery of the ink of any literal occurrence of any accepted answer, without restricting the match to a privileged occurrence. Compare the union of returned boxes to the reference ink on the corresponding orientation plane. Use pixels of at least half opacity in each clean typeset glyph as its ink. If none reach half opacity, use all of its darkest pixels. A covered answer must capture at least 90% of **each** nonempty character's ink mass by pixel count and no more than 10% of any other character's ink. Also report strict full-ink agreement and whether the cuts could have supported any correct interval. A space with no ink may leave the spoken boundary ambiguous. Report text accuracy of the camera proposal separately. The number of foregone answers owing to the camera is the difference between questions and reachable answers. The remaining gap concerns ranking.

Report results by language and image condition. Compare success on **both** questions of one article with 10,000 paired article resamples by PCG64 seed 849113 and percentile 95% intervals. The primary paired contrast is dual versus original on clean pages. Require a positive lower limit in each language before claiming an advantage for the reading signal. Separately require a positive lower limit for dual versus reading in both languages to claim that the pixels help after recognition. Otherwise keep the added views experimental. No change to the primary article criteria. The camera and the selectors use a single GPU or CPU at a time. Allow 19 GiB allocated on one 4090 and 16 GiB host RAM for at most three hours per inference job. Allow one CPU core, 5 GiB and two hours per auxiliary step. All units have zero swap.
