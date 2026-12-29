# Can a reader follow two questions on the same printed paragraph?

A passage model can work when text is printed for it and fail on an ordinary page image. The [earlier print test](../reading-paper/) used intact 32-pixel cells. Here the typeface, pitch, spacing and image formation change. The underlying problem is reading the paragraph to answer two different questions without a supplied list of answers. We measure a complete return and also ask which visual information the system lost.

## Source

Use the official [DRCD](https://github.com/DRCKnowledgeTeam/DRCD) **development** articles only. The existing immutable reservation guard in the parent ILM repository must screen all records before selection. No reserved text is a prompt, target, lesson or negative example. Exclude the reserved titles, IDs, matching paragraphs and normalized 64-character overlaps. Require no shared normalized title, question or 64-character passage run with DRCD training. Omit repeated normalized questions and paragraphs across admissions. Verify the authentic source and answer offsets. Hash and retain the addresses privately. Earlier project evaluations used this development corpus, and pretraining may have included these topics. Treat the result as a repeated diagnostic of physical transfer, not untouched confirmation of general language ability.

Choose up to 96 distinct article titles by ascending SHA-256 of `press/1/` and the official article ID. Select the first eligible paragraph and first eligible pair in source order. Require an intact single paragraph of 128–448 printable characters, questions of 3–80, and a first complete answer of 1–48 for each. At least one answer must be unique in the passage. All nonempty answer strings, after whitespace removal and NFKC normalization, must be disjoint across questions. First-answer intervals must have no shared position. Exclude control characters, unsupported type in either font and missing original first-answer offsets. No insertion or editing of content. If fewer than 64 articles qualify, report the count without a performance claim. Before any reading, freeze all source bytes, alignments and original target commitments for every enrolled question. Store all language data privately.

## One question, five forms

Keep the question in its original wording and use the existing typed question path. The native reader should accept the source in any of the following forms.

1. Direct typed text, printed and passed to the image model.
2. Anonymous EQG, with those very same marks.
3. An unchanged 32-pixel grid as an ordinary, unlabelled PNG.
4. Proportional horizontal text from Noto Serif CJK TC, 26 pixels, dark on pale paper. Start a new line before the next advance would cross 880 pixels. Use 16-pixel margins and 38-pixel baseline separation. This image carries no metadata or ruled cells.
5. That last raster reduced to 80% with a bicubic filter and stored as quality-72 JPEG before reading.

Use the final predictive [passage model](../reading-navigation/), retaining its highest joint address, if eligible. Measure the previously shipped native [Transfer reader](../united-reading/) on typed and raw input as a separate control. Ask the existing 8B companion to return a single exact quote from the serif and reduced pages without character labels or a supplied OCR transcript. Use its existing visual input for both the passage and the question. It must produce its own spelling and stop. Give it no gold data or answer range. Keep the 8B comparison separate from qualification of a small model. No manual corrections, special-case content, retries or voting. A rejected image, broken field or missing output is a failure. Keep omissions visible.

## Measurements and decision

Grade returned physical marks by source address. On arbitrary pictures, use the recorded positions only after closure to map each returned crop centre to at most one printed advance in its line. For an exact location the ordered sequence must equal a complete accepted answer interval. Ignore whitespace on both sides and reject duplicates and unassigned centres. Compare optional text readback by exact NFKC spelling with whitespace removed, no conversion between scripts. Score newly written answers by spelling and actual completion. Report native first and alternative location hits, complete pairs, ordered F1, recognized site coverage, support of both true answers before language scoring and actual file readback. A pair needs both questions correct on exactly the same page. Also compare latency with input framing, warm reading time, one-time load and system scope separated.

Use article-level 10,000-draw paired bootstrap intervals with PCG64(312031) on the rate of successful pairs. The primary diagnostic compares native typed and proportional inputs. Show all other forms separately. If either unruled input has fewer than 80% of the native typed pair successes or if over a tenth of answer sites are missing, prioritize a visual localization or alignment intervention. If the native typed reader itself solves fewer than one quarter of pairs, also pursue language improvement. Keep the original first test for any subsequent comparison. A successful user-facing route should survive a separately recorded call through the application and an edit to its source.

One run at a time. One CPU, 11 GiB on CPU, up to 18 GiB host on GPU, zero swap, at most one RTX 4090 D with a 23.5 GiB process cap and two hours per stage. Keep project evidence and original reservations unchanged. No new model fit in this comparison.
