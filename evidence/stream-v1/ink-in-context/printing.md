# Print and source checks before fitting

[Plan](protocol.md) · [Compositor](../../../research/ink_in_context/press.py) · [Cohort builder](../../../research/ink_in_context/compose.py)

**Source clarification.** The [earlier MLQA panel](../follow-ink/protocol.md) selected the monolingual **test** files. The original protocol incorrectly called the 338-article panel a development set. We corrected the description on checking the file paths before composing the pages. The archive paths are `MLQA_V1/test/test-context-<language>-question-<language>.json`. Use precisely the fixed article IDs already named in the plan. No new split or claim of unfamiliarity with the questions follows.

## Two drawings embedded in type

We recover the original pixels and both placements from the 128 articles in [the older release](../inline-reading/sources.json), with both prints for each. Matching means that the support, position and value of every nonwhite pixel of the cropped drawing agree, after removing all-white margins. Keep the selected rectangle as well as this tight crop. This distinction avoids counting adjacent punctuation as a correct return.

## Four drawings

Use the original order of the MLQA paragraphs. Give the first literal occurrence recorded for each of the two questions a drawing. Rank disjoint runs of one to three Han characters, other letter runs or digit runs by the digest of the document and two endpoints. Take the first two further runs. No word has to be recognised at inference. A page without two such spans, or whose answer breaks a grapheme, does not supply the four-way test. Use the 960-pixel-wide text area and alternate font families of the existing evaluation print. Keep the page upright, lossless and free of camera noise in this test of pixel recovery. Count original intact pages with any detected mark as a false alarm regardless of what the writing says.

Take distinct ink images in hash order from the published set of 38,547 [Kuzushiji-49 test images](https://codh.rois.ac.jp/kmnist/index.html.en). Use no labels. Trim exterior black background and rescale the grayscale ink, preserving aspect, to fit 24 pixels. Reject blanks, exact repeats and earlier target images. Give all four the same advance when setting the page. Only the two answers trade places. Check all image bytes outside the four rectangles for identity and verify the other two drawings are unchanged. Use the earlier MLQA language tags and group linked translated articles by shared publisher question IDs in the complete monolingual files.

The two initial corpora had exposed questions and existing published results. These four-way edits, including the way of choosing and inserting distractors, are specific interventions. The background text is genuine. The combinations of text and drawing are constructed. Passing this test would show which inserted mark goes with which question. It cannot establish that the reader can translate ancient Japanese or that it understands ordinary historical documents in the absence of these edits.

## Teaching images

Use the earlier SQuAD and CMRC training articles only. Screen out exact matches to normalised panel pages or questions. A document-specific hash selects two, three or four positions. Follow the same span convention as in the test material with the corresponding number of distractors. Use the [cursive training subset](../handwriting/materials.md) independently of its class labels. Rescale individual signs to between 18 and 29 pixels, varying their width and height together. Exclude exact tight rendered matches to either evaluation set and any previous training drawing at this scale. Only images that have survived those exclusions can enter the learner. Sort locations in text order. Neither the class labels, the hand identity nor the order of questions sets the candidate order.

## Credit and sharing

Kuzushiji images are from the KMNIST Dataset by the ROIS-DS Center for Open Data in the Humanities, adapted from the Kuzushiji Dataset by the National Institute of Japanese Literature and others, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [NCCU training images](https://github.com/nccuviplab/CursiveChineseCalligraphyDataset/tree/91595954ff16a0a9a3e522d7ed7e3f38d22c24c1) retain their [original notice](../handwriting/NCCU-LICENSE.txt). This release contains code, counts and digests. It does not grant additional rights to the underlying materials.
