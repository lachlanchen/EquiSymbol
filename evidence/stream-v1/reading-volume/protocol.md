# Reading a document as one stream of evidence

[Lines](../printed-lines/) can locate evidence on research pages. On 149 questions with verified support in the original PDFs, the top region supported 24 questions. A correct interval on another page could never win. Chinese text can have no printed word separators. The [bilingual camera experiment](../paired-type/protocol.md) compares characters, but its short sessions cannot determine whether the system can find evidence in an unfamiliar long document. This is a prospective test of one inference change. Hold all learned states fixed.

## Question

Can the reader compare all locally legal answers under one distribution, with more attention on passages where the eye can follow a longer part of the question? Test whether this gives better answers than the current single-region selection and than pooling under a question-blind prior. Compare with looking at only a few regions before performing the full read.

[Clark and Gardner](https://aclanthology.org/P18-1078/) studied cross-paragraph normalization in reading comprehension. [Matching statistics](https://www.cs.helsinki.fi/u/tpkarkka/opetus/11s/spa/lecture09.pdf#page=13) describe the length of the longest common prefix from each query position. Use those ideas on anonymous pictures of marks with an explicit return path to the page. We claim no priority for those two operations.

## A physical prior and one decision

The input to the new comparison is the question strip and a set of page strips. Upper-case Latin keys share the key of their lower-case form. Delete only the known blank and the fixed punctuation class of the [earlier visual measurements](../../../equisymbol/visual_terms.py) while forming the prior. Comparison uses exact glyph images, including literal crops. Neither token or character labels, script names nor an external word segmenter enter the prior. Keep the actual streams intact for the answer reader.

For position $i$ of the reduced question, let $\ell_i$ be the length of the longest prefix starting there that is present in any single reduced page. Let $c_{ij}$ count every start on page $j$ matching that many positions, including overlaps. Ignore $\ell_i=0$. A randomly selected match puts $c_{ij}/\sum_k c_{ik}$ of its support on page $j$. Assign weight $\ell_i^2$ to that distribution. Add one background observation shared among pages in proportion to the number $n_j$ of original marks in each. The normalized attention is

$$
 a_j=\frac{n_j/(\sum_k n_k)+
 \sum_{i:\ell_i>0}\ell_i^2 c_{ij}/(\sum_k c_{ik})}
 {1+\sum_i\ell_i^2}.
$$

Two factors of length give additional influence to continuous matches. This is a hypothesis fixed without answer scores. There is no search over powers, background weights or the document language. The numerical implementation must agree with an independent enumeration on small strips.

Compute the regular Root scores inside each page with a fresh question. Every interval starts at one owned position in one window. Each page supplies its best interval with address, total interval mass and eight learned strip masses before the final normalizer. Weight every such value by the page prior. Add the weights for identical learned strip addresses across pages. Treat every quoted location as a distinct action even when the wording coincides. Compare every page's best interval and all eight pooled alternatives with one denominator. Keep ties in page, then position and endpoint order, with learned strips last. Preserve the original crop and the recognized version of every returned quotation. No sampled choices and no text repair.

## Material

Measure both complete MultiFieldQA collections from [LongBench](https://aclanthology.org/2024.acl-long.172/). The [corpus archive](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) has SHA-256 cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64. Before registration a source-only census found 150 English questions on 112 distinct contexts and 200 Chinese on 142. English contexts span 4,493–64,118 positions, Chinese 1,233–16,733. The passage questions fit within 256 glyphs. Repeated contexts stay together. Keep duplicate questions. Require all 350 rows including examples whose wording cannot be painted or whose answer cannot be copied.

Read only the source context and question fields before all responses close, omitting answer fields from every inference record. Preserve the publisher row number, original input digests, print instructions and order. Check exact training matches and normalized runs of 47 alphanumeric positions against the supervised passage and turn training sources. For a permissible overlap check use a 47-position window sampled every 47 positions of one side as a prefilter for exact **94**-position runs only, and label that threshold. If using the primary 47-position threshold, screen exhaustively or with a shorter guaranteed seed and full verification. Also check whole normalized questions. Never discard a case after measuring. Other possible prior exposure remains unknown.

Render each distinct article once. Replace each whitespace character with a blank. Wrap greedily in 900 pixels at a blank if one occurs within the last 16 positions of the line, otherwise at the width limit. Do not reword, insert headings, repeat context or print the question inside the document. Keep up to 32 lines or 3,200 source characters on each sheet. Use one common typeface, Noto Sans CJK regular, at 24 pixels with 36-pixel baselines. Preserve all positions in the typed comparison. Record any unsupported character explicitly, retaining actual renderer output. Reset the prior and reader on each question. Alternate pages and articles only as described below. The result measures reading newly typeset research documents. It does not reproduce the official benchmark, certify novel content in all prior training, or test arbitrary camera distortion.

## Runs and controls

Use Pair and Table independently on the same original images and supply typed questions. **Pair** is the main optical test here, fixed before either fit. Always show Table too. No choice of weights or changes to the short-page decision using this material. If the short-page experiment selects Table, it must satisfy its own criteria here before use on long articles. Also run one camera-free input through the very same procedures using typed article strips. A page that cannot be read stays in the denominator with a missing address. Every unreturned answer earns zero.

* **Sweep** reads all legible pages under the visual prior.
* **Uniform** reads exactly the same windows, with prior $n_j/\sum n_k$. This is equivalent to assigning each window its owned width divided by the whole legible length.
* **Match** applies the frozen paragraph selector to these same legible pages, then reads its first result. **First** reads only the first legible page. **One** reads only the highest-attention page. **Three** renormalizes the same visual prior over up to three highest-attention pages and performs that partial read. Attention ties use source order.
* **Exchange** asks the same question of the next distinct article in first-occurrence order in that language, wrapping around. Use Sweep unchanged.

Reuse each page's neural computation within an input and a question. Include a separate alternating warm and unshared time comparison for Three and Sweep on the first 12 distinct documents per language. Use their first question. Measure the real saved number of neural windows on every article. Time physical input, indexing, reading and answer production separately. Do not infer a time gain from counts.

## Endpoints

Archive original output packets, locations, full probabilities, all page summaries, support counts, reading options and any exceptions before joining target strings. Verify every delivered spelling against its glyphs, every quoted address and original pixel stream. Do not publish source bodies, question or answer text, renderings, screenshots or private outputs from these materials. Report aggregate checkpoints, costs, traffic and first failures by type.

Measure clean alphanumeric F1 on the free answer. Normalize to Unicode NFKC with case folding. English units are maximal runs of letters or digits. Chinese units are individual letters or digits. Use multiset overlap with the highest-scoring available original reference. Also report normalized exact equality, string occurrence in a reading, the number of distinct documents with all answers exact, position of first matching evidence, delivery, failures of character encoding and predicted probability. Empty or undecodable replies and empty reference units earn zero. If no accepted reference is a contiguous unit sequence on the page, keep the example and report the ceiling on literal answer availability separately from reader ability. This is a spelling and overlap endpoint. A semantic claim requires separate judgment.

Average questions within the original document, then distinct documents within language, then languages equally. Report raw question means too. Sample whole documents with replacement in each language in first-occurrence order. Use 10,000 draws, PCG64 seed 30270121 and equal-tailed linear percentile 95% limits on paired differences. Use shared draws for every control. Require positive pooled lower limits in F1 over Match and Uniform and over Exchange in **each** language, no point drop over Match larger than two points in either language, and at least 95% packet delivery in each language for a gain. For recommending Three, require in addition a paired F1 lower limit over Sweep above −0.02 per language and lower median actual reading time on each 12-document group. Report the entire roster irrespective of outcome. Keep Match on a failed qualification. A negative comparison can still indicate whether the prior found evidence before the answer failed.

One measured owner at a time. Use CPU source and scoring jobs at most 11 GiB RAM or one 4090 D for camera and answer collection, at most 20 GiB host RAM, 23 GiB device allocation. One CPU core, no swap, no extra downloads. Separate jobs by input and language as needed, maximum four hours each. Keep total new study files below 22 GiB. Test actual application delivery before recommending a change.
