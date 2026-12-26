# The page, the question and the answer

[Protocol](protocol.md) · [English, simplified and traditional releases](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data) · [Selection and source hashes](../../../research/parallel_pages/selection.py)

Use each edition as published, including traditional spellings. No script conversion. Show the passage as a single image made by the [regular compositor](../../../equisymbol/visual_dialogue/ink.py) of the visual reader. Also render the question, a line for each of the four choices (for example, A. followed by a space and the original first option), and one final sentence. Use the following instructions for the three corresponding editions.

| Edition | Last line |
|---|---|
| English | Reply with only the letter of the correct answer. |
| Simplified Chinese | 请只写出正确答案的选项字母。 |
| Traditional Chinese | 請只寫出正確答案的選項字母。 |

For reversal, keep the labels fixed and present the four original choices in reverse order. Use the original unaltered source of the next article in the same edition for exchange, with the correct request still in print. For typing, use the same string as in the original request picture. The source remains the correct image. Apply the stock [prompt path](../../../equisymbol/visual_dialogue/prompt.py), including its treatment of zero-width layout controls, ordinary display face, no damage or cropping and 768 and 384 positions respectively for the page and question image. If a glyph lacks coverage, stop and account for it before inference. Preserve hashes of each unscaled display, complete quantised model input and prompt length in the private release. Use the existing byte-exact activations storage method.

Take questions in ascending source-number order, presentations in the order original, reversed, exchanged, typed. Stable sort by prompt length and form batches of at most eight prompts with at most 4,096 padded prompt positions. Use ordinary greedy generation for at most 16 decisions, including stopping, without inspecting or restricting the vocabulary. Write every decision into the reader's glyph alphabet and feed back the action recovered by the interpreter. Preserve both the delimited path and each displayed answer. No histories shared between requests. Publish terminal weight hashes, packet hashes, sample sizes, complete, capped, unparseable and correct counts, and measured costs.

The only adaptation sources for these three arms are the previously bound [visual course](../visual-dialogue/training.json). Remove exact matches after NFKC, case folding and removal of whitespace on the whole question or passage against any complete course page, question or reply. Separately exclude exact UTF-8 question overlaps with the new nine-language course. No test key or sample from that course enters this comparison. Any natural overlap with the historical use of translated sentences remains a limitation. The three raw source file SHA-256 values are bound in [the source module](../../../research/parallel_pages/study.py).
