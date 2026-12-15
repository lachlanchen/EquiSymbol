# Whole sentences from visual endpoints

A region can carry substantial evidence even if no single word inside it dominates. The [region reader](../../../../radial/ilm/evidence.py) sums the joint probability of all answers whose two endpoints fall inside a supplied boundary. It returns the entire region as an original glyph stream and a separate answer with freely chosen endpoints. These answers can have different locations. The distinction mattered on [WikiQA](https://aclanthology.org/D15-1237/). The long-answer continuation selected 64 relevant sentences out of 126 answerable questions, but **none of its free spans reproduced a whole relevant sentence**. The comparison with ordinary short-answer training failed.

## Test on a different collection

Use the [original Microsoft Research release](https://www.microsoft.com/en-us/download/details.aspx?id=52419) and the [fixed protocol](protocol.md). The development collection contains 296 questions, 293 documents and 2,733 candidate sentences. Of these questions, 170 have no accepted sentence. Forced selection gives no credit there. On 126 answerable questions across 125 documents, 100 have only accepted sentences longer than 96 cells. Five complete inputs, including two answerable ones, failed the font check and count as misses for every method. The candidates and their order were given. Titles and labels were withheld. Neither WikiQA training nor test rows entered the study.

| Selection method | Correct / 126 | Mean reciprocal rank | Correct / 100 long only |
|---|---:|---:|---:|
| First in document |64|0.659|53|
| Shared glyph counts |54|0.582|49|
| Original endpoint model |60|0.645|50|
| Short continuation |65|0.667|55|
| Long continuation |64|0.663|55|
| Long with question erased |64|0.662|53|
| Long, ratio against erasure |44|0.519|37|

For the long continuation, changing the question to a blank changed the winner in 58 of the 124 rendered answerable cases. Intact questions gained 15 hits and lost 15. Relative to short training, the difference was −0.79 percentage points (95% document interval −4.0 to +2.4). Against the first sentence the interval was −8.60 to +8.73 points. Against the erased question it was −8.73 to +8.66 points. Removing overlaps with the screened SQuAD training text left 123 answerable questions, with 63 hits after either continuation. This screen covers the named training collection only.

## What changed in training

From the same [381,666-parameter model](../../page-encoder/extent-free/) the two continuations received 1,032 updates and 32,256 examples each. The [input schedule](inputs.json) changed one request in every eight. Each of 1,008 eligible SQuAD 1.1 training questions with single reference widths of 97–239 glyphs appeared four times. Its control question had a short answer in the same padded length bucket, on the same page for 838 matches. There were 907 distinct controls. No extra weights were learned outside the existing architecture.

On the repeated English XQuAD passages, exact answers went from 428 to 442 with short training and 434 with long training, out of 1,190. Chinese went from 194 to 226 and 215 respectively. Long training produced 17 free answers longer than 96 across these two languages. It still got none of the 13 answers that required this width. One of those 13 responses exceeded 96. Learning to extend an interval does not by itself locate both ends.

An RTX 4090 D took 16.42 seconds of optimizer time for each [short](short.json) and [long](long.json) continuation, with peak allocation 786,511,360 bytes and about 2.51 and 2.45 kJ respectively over the recorded board intervals. The earlier training is additional. The [output release](freeze.json) contains digests and totals only. The source archive, text, returned pixels, indices and unrounded per-question scores remain local.

## Verification

For starts $i$ with normalized probabilities $a_i$ and legal end distributions $b_{j|i}$, a half-open interval $[s,e)$ receives $\sum_{i=s}^{e-1} a_i\sum_{j=i}^{e-1} b_{j|i}$. For disjoint regions these sets of ordered pairs are disjoint. The omitted mass includes all crossings and gaps. Normalizing the ends after cropping would change the answer. The implementation reduces blocks of rows in log space, without storing the full square matrix. The selected interval travels as a 96-byte balanced coordinate packet. Copying unmodified pixels at the decoded address also works for a drawing with no name.

A [separate calculation](audit.json) checked all 8,886 free responses, 3,492 learned region choices and 16,188 interval probabilities before opening relevance. The maximum numerical difference was 2.05 × 10⁻¹⁴ or less. In the initial output file the shared-glyph baseline reused the field name of a source exposure flag. The first check caught the collision. The revised check independently verifies the baseline and the [grader](../../../../research/grade_ilm_evidence.py) takes exposure from the original input file. No response was regenerated. A [second recount](recount.json) reconstructed the [results](result.json) and 106 paired intervals from source rows, physical addresses and saved rankings. This experiment supports a way of tracing evidence, with no claim of improved relevance or general language generation.
