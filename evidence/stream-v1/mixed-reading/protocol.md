# A picture in the middle of a sentence

[Common reader](../visual-input/) · [Previous intervention](../visual-input/edits.md) · [MMMU benchmark](https://arxiv.org/abs/2311.16502) · [Original data](https://huggingface.co/datasets/MMMU/MMMU/tree/876ce5cb130f7f7e290ce4d9984357737d4db5cf)

One unrecognized mark currently sends every word through vision. A photograph inserted into a line of text gets reduced to line height. Both effects matter when a reader asks a question with a diagram, an equation, an unfamiliar handwritten sign or several illustrated choices. On a previous check a drawing substituted for one character made the model answer about the wrong city. This check measured one failure. It gave no estimate of accuracy.

## Change to the reader

Take a single anonymous stream of glyphs. Recover contiguous runs of fully legible writing through the fixed alphabet and verify their spelling round trip. Put visual projections of the unresolved rectangles **where they occurred** in the sentence. Only the pixels, their order and the public alphabet can determine the split. Never use an attached transcription, source name, category, answer options supplied separately or a stored answer. Keep the exact editable stream. Form ordinary chat embeddings and the original spatial positions. Retain the existing lexical, photographic and positioned paths where the stream does not call for both channels. Preserve an opt-in all-visual reading. Bound the number of visual runs and total positions up front. Fall back to the original visual projection on unsupported layouts. Record each fallback and abstention.

Use the established prediction adapter and repeat with untouched Qwen3-VL-2B-Instruct. Freeze both models. All conditions use the same model for writing and the same visible output policy, including reading each emitted group back before the next decision. No crop selection at the keyboard. For a stream containing one familiar string and a single drawing, a single run of arbitrarily long familiar material on each side should require no visual positions. Measure the actual number of positions and the elapsed cost. Avoid conflating shorter sequences with faster processing.

## An external task

Use only the original validation files of [MMMU](https://github.com/MMMU-Benchmark/MMMU) at the linked data revision. Include the following subjects, fixed from the file inventory before reading the questions.

Accounting, Architecture and Engineering, Art, Art Theory, Design, Economics, Finance, Geography, History, Literature, Manage, Marketing, Math, Music, Physics, Psychology, Sociology.

Include every multiple-choice item with at least one inline picture in the question or choices. Preserve the authors' order, words, picture references and choices. Insert each actual picture at its marked position as an anonymous rectangle, even on a repeated use. Label the options A, B, ... and close with the same request to give just the letter. Derive one EQG packet and recover all model inputs from it, discarding paths, metadata and typed strings. Report coverage of the original files and all exclusions. Failures of the channel or output count as misses, even if an input is too large. Keep all open questions outside this particular denominator. The resulting scores measure this subset and prompt. Pretraining exposure is unknown.

Measure five conditions per reader. Allow 48 decisions including stop. Use one request at a time.

1. The original compact picture of the entire request, up to 384 merged patch positions, using the same wrapping and rendering as the released reader.
2. The same picture with a larger allowance of 1,536 positions.
3. Pictures and lexical runs interleaved as proposed. Share up to 1,536 positions across at most eight rectangles. Use the same dimensions for each individual picture in both split conditions.
4. Put those pictures first in their original relative order, then the same lexical pieces, preserving the token sequence of every piece. This changes position while retaining pixel shapes, lexical evidence and overall length.
5. Exchange each picture for a different one from the same subject, using cyclic source order with a different request and distinct visual content. Leave the rest of the question in place. This tests sensitivity to the diagrams, including the options themselves when illustrated.

Before scoring bind the full request set, all forms of each request, both models, all emitted glyphs and actual stops. Read no labels or explanations in selection, preparation or inference. Attribute no model answers to the publisher. Keep all questions, original media, individual answers and weights private.

## Decisions

Count a complete, valid, naturally stopped reply containing only the correct single uppercase letter after trimming whitespace. Keep a supplementary score for a correct initial letter followed by a word boundary or the end. Never shorten a generated answer for the primary outcome. Also report format compliance, picture use, timing, shorter and longer prompts, and scores by subject and number of picture placements.

Use paired differences on the original questions. Give two-sided percentile intervals from 10,000 PCG64 draws with seed 1200384, grouping identical questions together. The primary reader uses the prediction update. Require a strictly positive lower 95% bound over both whole pictures and the exchanged condition to recommend a mixed route for diagram questions. Separately require a strictly positive lower bound over leading pictures to claim an advantage for location. Test these as conjunctions. Report untouched-model results independently. Preserve plain typed prompts, arbitrary page photos, pre-existing ink packets and returned output formats. Use the mixed path by default on appropriate input only after the primary criteria, compatibility checks and real browser replay succeed. Otherwise keep an experimental route and preserve current behavior.

Reserve one core, zero swap, 8 GiB host RAM per preparation or analysis with a 90-minute limit. Use one RTX 4090 D per fit-free generation, with 20 GiB host and 19 GiB allocated on device, for at most four hours per arm. Record preparation, loading, generation and answer recovery separately where separable. Record board energy when available. Keep the source papers and earlier outcomes intact.
