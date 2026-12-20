# Can an image point to its own headword?

An ordered quotation can fail before any book opens. In the [first shelf test](../visual-library/README.md) the writer missed 207 of 512 requests for character forms. In 194 of those misses its generated heading differed from the requested character. The page reader got 492 answers right given the correct page. This separates a useful intervention from a change to the page writer.

## Intervention

Teach one small visual network to point to a single subject cell or decline, from the whole question picture. Keep the actual crop even if the drawing has no transcription. For a sufficiently clear match to a typeset sign in the alphabet of shelf headings, use the visual address to open the page. Otherwise use the existing freely generated heading. The ink path gets no transcription, line boundaries, requested fields, source positions, language or indication of the right shelf. The alphabet is reference data. Its headings, including test subjects, are available at inference. The matcher can only derive a name from a picture. It has no answer strips or preferred order.

Compare against the unchanged trained visual reader, with identical questions and page writer. Both have access to the same edition. Every question must produce or miss its own answer. Freeze both sets of outputs before reading the requested sequence. No choice between outputs based on fluency, page availability or score.

## Sampling

Use the 4,096 original training families for point supervision. Vary the sentence around the subject, position, print, camera damage and line length. Include English word entries with no Chinese target even in Chinese sentences. Use synthetic marker ink to make labels only, never as a model input. No evaluation template is used for training. Select and freeze the alphabet, prompts, training law, matcher thresholds and model settings before fitting.

Fresh subjects come from the same regular shelf of 484,756 entries. Exclude prior supervised subjects and families and the training and evaluation panels in the visual library, inline, chronology and illustrated guide studies. Exclude reuse of earlier stage drawings and of drawings within this panel. Use a new salted SHA-256 order, the original four review questions per subject and the original conditions on printability and available stages. Take up to 128 characters and 96 Roman-script words, rotating the six word sources. Require at least 64 per group. Retain all earlier review phrases and mild camera distortion in both languages. This tests new entries with familiar families of evaluation prompts, not unconstrained generalization to new styles of question. Show the original 224-family panel separately as a reused diagnostic.

For a separate localization control on fresh characters, insert an authentic book drawing in place of the modern character at the same cell size, preserving the line wrap and camera treatment. Score the location and exact source of the returned crop, without credit for identifying or explaining ancient writing. No historical drawing is required to have a modern code. Report point coverage on ordinary and replaced questions, the fraction within five pixels of the centre in each axis, false accepts on word entries, alphabet coverage, raw exact title, and complete stopped visual answer.

## Decision

The outcome is exact ordered original ink with the real stop, missing answers counted wrong. Give equal weight to families. Draw 10,000 paired percentile bootstrap samples within group with PCG64 seed 1200372. A release as the preferred heading reader requires at least 80% exact character headings and 80% complete character answers on fresh entries, a positive lower 95% limit for the change in complete character answers and a lower limit of at least −5 percentage points on word entries. Also report language, requests with both orders correct, absolute failures and gains. If it misses any criterion, keep the previous route and preserve all outcomes.

Use one RTX 4090, at most 19 GiB allocated device memory and 20 GiB host memory, no swap. Allow two hours for a fit and four for response collection. Keep training, inference and alphabet costs separate. These measures concern ordered visual quotation. They do not grade explanatory prose.
