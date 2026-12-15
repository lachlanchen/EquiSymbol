# Reading ordinary print as a stream of shapes

## Observed problem

A [camera pass](../result.json) on unmarked printed questions recovered
the requested record on 584 of 2,048 pages. The question pointer received
a stream containing its canonical subject glyph on 1,692 of those pages.
The subject can be visible and still difficult to select. It was sometimes
missing from the stream altogether. These counts motivate a different
front end. A full photograph, the original crop for a single character and
the canonical glyph supplied to a reader serve different purposes.

## Enrollment before fitting

Use the 13 recorded [document collections](../../../../../flow/material.json).
Use the same source sample as the previous continuous-print adaptation.
Read only the fitting portion and exclude its validation families. Take
at most the initial 640 code points after the recorded canonicalization.
Enrollment uses no retrieval prompts, manuscripts, answers or held page
placements as training examples. Exclude lines with exact held questions
and record any collisions. Optical targets may repeat across partitions,
including individual type identities. The new training concerns impressions
and line geometry. It does not withhold every character from language training.

Use real font masks, varied size, typesetting advances and optional perturbation
of the rendering. Include Latin words, Chinese and mixed lines. Use the
Medium and SemiBold CJK typefaces and additional Latin faces in the earlier
training press. Allow fallback fonts for missing shapes. No examples from
the two Regular faces of the original image evaluation, or AR PL UMing,
enter this new fit. An earlier reader and the original press may know the
same type families. Preserve the original observation in a second, positionally
aligned stream during deployment.

## Evaluation images

1. Reuse all 2,048 unmarked [original images](../sources.json) as an
   engineering comparison. Their results have been inspected. Verify the
   typed, raw and phase decisions from the prior records.
2. Take the first requested order in each language for every one of the
   512 [later families](../../singles/refinement/reuse/width/panel.json).
   These questions have been used with supplied documents. They are
   different from the original camera cohort. Do not access their answer
   grades. Require the decoded input text to reprint exactly to the source
   pixels and to reproduce its question hash. Preserve all identities.
3. Give each new question two browser impressions, 29 CSS pixels in
   Noto Sans CJK SC Regular and 25 CSS pixels in AR PL UMing CN with
   Noto Sans CJK SC Regular fallback. Capture each actual browser paragraph
   at unit device scale. Pages use native line breaking and ligatures.
   Keep margins and the entire paragraph. Do not supply HTML, text,
   bounds, font or style metadata at prediction time. Record fallback,
   missing glyphs, browser and font versions. Keep originals private.
4. Retain the calibration and test family assignments. Lock both image
   releases before measuring their new outputs. Score separately by
   renderer, language, font and split. Earlier language exposures are
   disclosed by cohort. The browser study transfers to a new renderer,
   resolution and set of families. Its second face changes font and size
   together. It does not test a handheld camera.

The code, target representation, comparison arms, scoring rules and adoption
thresholds will be fixed before training. One preparation or verification
at a time on one CPU, at most 5 GiB of memory, no swap and 45 minutes each.
