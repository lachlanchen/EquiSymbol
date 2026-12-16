# A price and a quality for the same real question

[Article sources and first reservation](../answer-prediction/transfer/protocol.md) · [Visual method](../pooled-reader/protocol.md) · [Whole-page inputs](../pooled-reader/transfer.md)

The compact system can save two orders of magnitude in learned weights against a larger visual reader. Its quality, speed and ability to replace a general vision-language model remain open. Here the comparator can generate a reply while the compact system can point to a printed region. Measure where the two solve the same job. This comparison is registered before either system sees these questions in inference.

## Inputs and outputs

Use every question on every one of the 256 reserved passages. The 512 responses come from English news and reviews in [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and Chinese news and reviews in [M2QA](https://github.com/UKPLab/m2qa). Use identical unmarked PNG bytes and identical question wording. The visual reader receives the question as printed cells while the generator receives it as text. Keep articles, questions, references, images, individual outputs and measures private. Release aggregate counts, time and hashes. Any use is limited to the stated evaluation.

The compact candidate is **Aligned** with the question camera. Keep the earlier camera with Predict, the larger Pages reader, and the other three pooled training conditions as descriptive controls. Make no change to those outputs for comparison. Use the unadapted [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) in its original bfloat16 weights at revision 89644892e4d85e24eaac8bacfd4f463576704203. Its [visual and language paths](https://arxiv.org/abs/2511.21631) run locally. Its training on these public sources, if any, is unknown. It is also the origin of the offline linguistic targets of the pooled model. It never sees the reserved articles during that transfer.

Freeze three sets of generator responses before grading. Use the publisher's processor, standard single-user conversation, one request at a time, original pixel area settings, greedy decoding with cache and up to 96 generated pieces including termination. Use identical instructions for page and text, adding the source after the instruction for text. Use only the question and instruction as a third control. Run each source on its own. Do not load adapters, use region proposals, supply options or examples, rerank, postprocess answers or try alternate prompts. Record the exact rendered request hashes before the first generation, all input and output piece counts, actual stop and raw text. Use the original image as the first content part in the image condition.

English instruction, followed by one space and the question

> Copy the shortest continuous passage fragment that exactly answers the question. Give only that fragment in the original language. Question —

Chinese instruction, followed immediately by the question

> 从原文中摘录能准确回答问题的最短连续片段。只输出原文中的这个片段。问题——

For the text control append two line breaks followed by the source, without an additional label.

## Paired comparison

For the visual reader keep its original **physical** score. All visible marks of a correct interval must be present with no extra visible mark. Empty outputs or overlong inputs are wrong. For the generator require an actual stop and exact agreement with an accepted surface after removing only whitespace. Keep punctuation, case, script and the original Unicode sequence. This gives the generator credit when correct lettering could correspond to several locations. Also report its conservative count when the answer occurs exactly once among all possibly overlapping starts in the visible original. A unique matching surface can identify a location, but does not itself provide its pixels. Count exact strings, strict whitespace and ungrounded replies separately. The generator never gets a transcription of the unmarked PNG in the image condition. The visual reader receives neither a transcription nor a candidate answer string on that route.

Use the first 64 passages of each collection as reserved. Retain both questions. Report both right, neither right, one right, paired gains, losses and percentage-point differences. Give 95% percentile intervals from the same 10,000 passage resamples and seeds as the [original specification](../answer-prediction/transfer/protocol.md). Report equal-weight means over the four collections. For quality parity require the lower paired limit of Aligned minus the optimistic stopped image score to be at least −3 percentage points **in every collection**. Require a strictly positive lower limit for the image generator over the question alone on the macro score before treating it as a competent image control. Do not equate these thresholds with reliable open conversation.

## End-to-end cost

The timed input starts with the question (unlabelled glyph stream or text) and encoded page PNG, ends with the actual quoted pixels or stopped text, and includes page decoding, all model work and output extraction. Supply no earlier image state. Record model loading separately. In each collection take the same first eight pages and both questions, 64 queries in total. Time three passes after loading. Report pass totals, median, 95th percentile, failures and peak GPU allocation. Check every repeated answer against its sealed original. Use a single RTX 4090 D, one host CPU, 20 GiB host RAM, 19 GiB live tensors, zero swap and 90 minutes per GPU process. Request order, arithmetic and model-specific preprocessing can affect latency. These are serial requests in separate processes on the same board. Include a ratio of total time per correct answer and the absolute numbers correct in this timed subset. The subset can be unrepresentative.

Only count a hundredfold speed gain with compatible outputs, at least that reduction in total measured time and the quality and comparator conditions above. Count all learned parameters on both routes for a weight comparison. Report time and weights separately. The experiment concerns this extraction task and these implementations. It cannot establish a reduction in the compute required for general language learning.
