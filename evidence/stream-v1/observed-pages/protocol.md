# Reading real document pictures through the local application

A clean rendering can conceal failures in scene reading, a whole phone display or a dense page. Test the existing installed client and its local service on independent user-style tasks before inferring utility from synthetic paper or an example chosen for display. This diagnostic uses no new training. It measures four parts of one public release. It is not an official leaderboard score.

## Source and selection

Use the test split of [OCRBench v2](https://huggingface.co/datasets/ling99/OCRBench_v2/tree/c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b), [Fu and colleagues](https://arxiv.org/abs/2501.00321). Read only the image, question, identifier, task and source name to enroll examples. The three Parquet files must match the sizes and SHA-256 hashes in [source.py](../../../research/observed_pages/source.py). Keep the original questions, references, pictures and outputs local. Models may have seen these public documents during earlier training, especially the pretrained companion. No demonstration, example or instruction is appended to a question.

Use the Chinese cognition VQA collection ZH_DocVQA (64) and English cognition VQA collections Captured Doc (32), movie_poster (32) and RICO (32). Together these cover reading documents, titles and graphical interfaces. Within each collection rank records by SHA-256 of `observed/v1/{id}/{sha256(original bytes)}`, then released row order. Accept the first requested number with unique oriented RGB pixel planes across all collections. Restrict only to nonempty questions and decodable single pictures within the service's published envelope. Count exclusions. Keep every later application rejection in the denominator. If a collection has fewer eligible planes, retain the full available number, reporting a shortfall. If any has fewer than 16, limit the study to descriptive counts.

## Comparisons

For each source use the next distinct selected plane in its collection, cycling at the end, as a displaced picture. Keep the question unchanged. Compare these six actual paths on both inputs.

* The native page extractor reads a visual field and returns a quotation with the proposed spelling (`extract`).
* The bilingual quotation reader selects a short passage (`quote`).
* The window reader compares locations with absence before offering ink (`passage`).
* A compact visual reader frames the companion writer's view (`guided`).
* The same writer sees the whole page with a larger image budget (`wide`).
* The ordinary conversation entry takes an attached page and the question (`auto`).

Use the installed HTTP client in a fresh room on each call. Repeat no request on the basis of answer, speed, spelling or stop. Rotate method and intact/displaced order by selected index. Record wall times including the client, server times, abstentions, decoding stops, delivered spelling, and checksums of the answer glyph stream and the rendered PNG. Store the original answer files privately. Validate rendered glyphs independently of any grade. A service disconnect or terminal process failure interrupts collection. Resume only by verifying completed records. Capture endpoint and project source bindings, device, process and memory. Warm, serial latency is descriptive and includes different budgets, transport and completion lengths.

## Outcomes

After all original and displaced replies have been frozen together, join the publisher's answer list to the selected IDs. Normalize with Unicode NFKC, case folding and whitespace removal. Keep punctuation, numbers, currency signs and character order. Primary credit requires a complete model stop, visible answer, and exact match to any nonempty official spelling. A glyph-only answer is a missing transcription on this endpoint, even if its image might be readable. Score displaced answers against the same recipient gold. Repeated shared answers are possible. Also report maximum unit-cost Levenshtein similarity (one minus edits divided by the longer string length, clipped at zero) with the same completion requirement. Keep long prose as emitted. Missing references and empty or rejected outputs score zero. Short answers and conversational answers differ in length, so this is a strict task test, not an assessment of all useful information in longer explanations.

Report all four collections and the pooled count. For each collection and overall, compare each method with its displaced picture and each method with the whole-page writer on intact inputs. Use the same 10,000 paired bootstrap replicates per comparison, stratifying overall estimates by collection. Draw circular adjacent two-record blocks with replacement within each collection to retain some dependence introduced by the image cycle. Use NumPy PCG64 with seed 30261231, linear percentile endpoints. Show point estimates and descriptive intervals without selecting a best presentation or claiming independent confirmation. The fact that performance falls when evidence is removed can coexist with low absolute accuracy. Do not infer that one compact reader can replace the companion unless it reaches its quality and is faster on the same real tasks. Keep the chat entry and the optical paths separate in any comparison.
