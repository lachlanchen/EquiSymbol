# Look up the subject before speaking

[Failure in conversation](../visual-input/room/predict/origin.png) · [Learned book address](../verified-heading/) · [Indexed materials](../shelf/) · [Writing model](../visual-dialogue/)

Asked how 水 changed, a writer described a person with a droplet. The entry on this workstation has six original drawings, a reading and written evidence. Can the reader use such material on its own? In this experiment a reader has permission to use a reference book. Nobody uploads, crops or selects a page. The task is to open an entry from a question, see its actual contents and write an answer in glyphs. An ordinary conversation with the book disabled is a control.

## Conditions

Keep one shared Qwen3-VL-2B-Instruct body, the tested optical heading reader and the original prediction-trained conversational writer. Read the question into the common glyph layer first. Open the book using only the request picture. For a completed generated or optically selected title, show the ordinary numbered page with its original drawings and captions in the same permuted order as the earlier study. Preserve the entire picture as a positioned stream. Provide no field name, solution, transcript or candidate list beyond what the user asked and what the page visibly contains. Return the full reference as a separate, attributed visual source. A source is evidence available to the reader, never credit for its own answer.

1. Give the question alone to the writer.
2. Let the trained reader open a page. If the page cannot be opened, record a miss with the reason. Keep any wrong page and the free answer.
3. Supply the correct page directly. Reuse an identical input and response from condition 2 when possible. This is an upper control on address quality, not a bound on writing.
4. Substitute the next enrolled entry in the same collection in release order, wrapping at the end. Keep the question fixed.

Use the same greedy writer with 64 decisions including its end. Use one request per call so that an identical input can be replayed from the interactive model. Start a new turn without conversation history for every question. No fine-tuning, changes to spelling or automatic answer repair. Freeze every answer, mark sequence, stop, timing and view identity before attaching the reference values.

## Questions

Take 64 further character families and 64 further English word or component families from the same frozen training library. Exclude the families, names and previous matched drawings in the illustrated-order reservation, including its full earlier exclusion set. Exclude the new illustrated-order cohort as well. Rank names within collection by SHA-256 with seed 1200381. Prefer a balanced cycle through the existing English etymology field categories. Use only a pair of complete, distinct named fields occurring once on the displayed sheet and recoverable in both supported typefaces. The first pair by a fixed field priority must consist of targets with at most 40 ordinary partner pieces each. Neither may contain the other, equal the head, or occur intact in either question after normalization. For each Chinese subject require at least one dated form. Enroll at most one entry per family. If fewer than 32 qualify in either collection, report coverage and leave the decision inconclusive.

Fix all phrasing and the selection code before counting. Write two different question meanings for each entry. Ask one in Chinese and one in English, alternating which field is requested in Chinese by entry. Ask both as typed words and in a second typeface with simulated damage. Keep unseen or incorrectly opened subjects in all denominators. This is a controlled test of short source facts using real entries. Wording is constructed. The reference index includes the entries by design. The pretraining history of the base is unknown.

## Evidence and use

The primary outcome requires both questions correct on the same entry, with a natural stop and exact answers after NFKC, case folding and collapsing whitespace. Require the right entry as well for the autonomous reader. Give scores for individual questions, correct source, literal spelling, typed and pictured presentations, and failure causes. Draw 10,000 matched percentile replicates over entries with PCG64(1200381). For a recommendation require a positive lower 95% limit against the reader alone and the exchanged-page control on each collection and presentation, and at least half of all individual questions correct on each. Expose failures. Also compare the correct page with the opened page. Keep deployments distinct from exploratory demonstrations.

Separately show the unedited 水 request again with a source and preserve the drawings, question, attribution, answer and stop in the private record. Fix a further bilingual set for ordinary explanation and explicit translation before looking at those outputs. Give the same opportunity for an unsupported answer. Do not claim those examples measure historical accuracy. Check that a follow-up can see the reference page and that a new conversation forgets it. No reference to the book is needed to type, import glyphs or read an image.

Run one owner, one CPU core, up to 8 GiB host for preparation and analysis or 20 GiB for inference, no swap, one RTX 4090 D with 19 GiB allocated, up to 90 minutes for a CPU phase or four hours for a GPU phase. Keep private book content, answers, contexts and original per-item outputs on the workstation. Publish aggregate measures, digests, code and our own text only.
