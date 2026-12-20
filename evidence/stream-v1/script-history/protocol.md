# Show how a character was written

[Reading two named forms](../visual-library/protocol.md) · [Writing mixed answers](../inline-glyphs/protocol.md) · [Illustrations and sources](../shelf/)

A person asking how a character evolved need not know the names of the available scripts. The first illustrated reader saw no request whose answer used more than two historical drawings. Of its 4,096 questions on Chinese characters, 3,273 ask for two and 823 for none. Yet 1,061 of the 2,048 training entries contain three to six drawings. Even a good reader of a named pair can stop early.

## What to learn

Start at the final weights for [quoting entries](../visual-library/method.md). Continue once on whole entries and once with a single change. On the second encounter with each character remove between one and all of its historical drawings and renumber the visible rows. The model must shorten its answer accordingly. A page with no drawings needs an immediate stop. Both continuations see the same questions, title supervision, row shuffles before removal, questions replayed from the first training set, optimizer and budget in requests. They will differ in image size and number of training marks. Do not train or select on the new measurements.

The reader must see the question as a picture, write the headword, open a real source by the generated spelling, read the photographed table and emit the anonymous original marks in the right sequence. Its only available actions after opening a page are writing one of its numbered pieces or stopping. Repeated choices are possible. Neither a stage name nor the number of relevant forms is supplied to the decision except in the pictures. Keep the original greedy rule. No sorting, deduplication, script inspection or word-based correction of the answer is permitted.

For scoring, use the catalogue order of oracle bone, bronze, Spring and Autumn, Warring States, seal and clerical categories. This sequence describes the edition's arrangement. It cannot date any particular object, establish descent or exclude overlapping periods. Preserve exact addresses and disclose fused or ambiguous labels. Limit training to the original Chinese and English training pages. Keep all words, scans, queries, weights and predictions local except for newly authored question patterns and aggregate measurements.

## Questions and controls

Use the research shelf only. Exclude training and assessment titles and families from the original illustrated and mixed tasks, titles and families named in the visual dialogue training set, and heads used for our interactive examples. Exclude exact drawing matches with those earlier illustrated and mixed pages. Rank remaining heads by increasing SHA-256 of the UTF-8 string `script-history/1200367/` followed by the catalogue key. Take the first 128 distinct families with three to six distinct, separately labelled, printable drawings, at least one other row and two printable questions. Reject shared drawings across selected families. Report shortage. Require at least 64 families for a primary result.

For each, ask how the character evolved and request its forms in reverse order. Use both English and Chinese on every family. Include ordinary short questions that name no script or number. Keep assessment phrasings separate from training. Test the original reader and both continuations on the same inputs. Report wrong titles and failed lookups. In addition to the full procedure supply the correct page under each of five conditions.

1. Give the complete page.
2. Move whole rows and renumber them.
3. Delete one interior stage and renumber. All other original drawings must survive in order.
4. Remove all historical images. Retain the unrelated printed fields.
5. Hide all row captions while retaining numbers and contents.

Also repeat the original 896 headword questions through the full procedure, retaining their earlier separation into pictures and English word origins. This is a check on forgetting. No corrective feedback enters inference. Seal the new cohort and its rendering policy before training and all three output sets before grading.

## Decisions

Score only natural stops with exactly the requested ordered original pixels. A full procedure success also needs the correct entry. Within a language, require **both directions** on the same title. Average the two language indicators within each family. Report each language and direction separately as well. Use 10,000 paired family bootstrap draws with PCG64(1200367) for percentile 95% intervals.

The nominated continuation is the one trained with missing drawings. Require at least half on the full procedure and a strictly positive lower limit against the original reader. Require the same on the moved and one-deletion pages against the corresponding original-reader scores, positive evidence over hidden captions on complete pages and at least 90% immediate stops on empty sets. Require both original task lower limits above −0.05 relative to the earlier update. A separate attribution to removing drawings during learning requires a positive lower limit over the whole-page continuation on the joint event of successful complete, one-deletion and empty responses in both directions. Keep the existing product weights unless the full procedure, control and retention conditions pass. Report any failure without changing the questions or choosing a checkpoint on its results.

Use one RTX 4090 class device, one CPU core, zero swap and at most 19 GiB allocated device memory. Allow 20 GiB of host memory and four hours for each GPU phase. Allow 8 GiB and 90 minutes for each separate preparation and assessment. Verify restored weights and the exact image bytes of the complete answers. Keep the extended local edition for separate interactive checks only.
