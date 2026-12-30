# What a second page adds to a visual answer

Supplying two pages helped on some questions, but the reader often opened the wrong pair. Of 113 requests, it found both cited sheets and gave an exact answer just **eight** times with either automatic picture-based method. For a reader who already knows which pages to check, [open them together](../../../docs/ilm-client.md#read-two-pages-together) and inspect the originals.

We used 67 whole PDFs and 3,277 page images. Thirty-seven of the PDFs also appeared in the [one-page study](../long-documents/). Each item in the [corrected MMLongBench-Doc V2 edition](https://github.com/VectifyAI/MMLongBench-Doc-V2/tree/3aba3c6831a432ee882f763435f9ebe92ab75ed9) had a question of at most 96 characters and two cited sheets. Two references were outside the actual documents. Both remain misses in the table, including the controls that require the supplied pages. The [protocol](protocol.md) fixed these rules before retrieval. This restricted comparison cannot establish general document reasoning. Earlier exposure of the pretrained readers is unknown.

## Retrieval and writing

One opens the first result of Qwen3-VL-Embedding-2B. Two opens the top two. Pair compares the question to the sum of two page embeddings after normalizing the sum. Picture and typed refer only to the question used to search. The Qwen3-VL-8B-Instruct writer always saw a picture of the question and a single view of all the chosen paper. Each spread keeps the original page order and 16 pixels of separation. Each replacement control leaves one sheet fixed and substitutes another sheet of that document for the other one.

| View | Either page | Both pages | Answer | Answer and both | Mean answer by PDF | Mean page positions |
|---|---:|---:|---:|---:|---:|---:|
| One, picture | 62 | 0 | 10 | 0 | 6.72% | 2521.2 |
| Two, picture | 74 | 25 | 15 | 8 | 12.94% | 2514.1 |
| Pair, picture | 72 | 17 | 17 | 8 | 13.93% | 2514.1 |
| One, typed | 64 | 0 | 8 | 0 | 5.72% | 2521.2 |
| Two, typed | 80 | 29 | 18 | 8 | 14.43% | 2514.1 |
| Pair, typed | 79 | 21 | 15 | 7 | 12.69% | 2514.1 |
| Given both | 111 | 111 | 23 | 23 | 20.02% | 2513.4 |
| Given earlier | 111 | 0 | 11 | 0 | 8.71% | 2520.8 |
| Given later | 111 | 0 | 13 | 0 | 12.19% | 2521.0 |
| Replace earlier | 111 | 0 | 11 | 0 | 9.95% | 2513.5 |
| Replace later | 111 | 0 | 12 | 0 | 10.95% | 2513.5 |

An answer requires a natural stop and exact agreement after normalization of Unicode, case and whitespace. All raw counts use 113 as the denominator. The final column averages the number of visual positions used for the document over actual requests, including 111 for each supplied control. The limit was 2,560 for a page or spread plus 384 for the question. The [full scores](result.json) also give the more permissive book measure.

## What changed for the same questions

* Pair gained nine correct answers against One and lost two with picture search. Giving each document the same weight gives a gain of 7.21 percentage points (paired 95% interval 0.50 to 14.43). Against Two it gained two answers and lost none. It gained two complete page pairs and lost ten, a change of −5.22 points (−11.69 to 0.50). The comparison fails the selection rule for replacing Two.
* Given the cited pair, 23 replies matched. Eleven of these missed with either sheet alone, and nine missed with all four interventions. Keeping both sheets gave positive lower limits against both replacements and the earlier sheet alone. Against the later sheet the change was 7.84 points (−0.50 to 16.79). Thus we cannot establish that both sheets helped by the [four specified comparisons](protocol.md). The label alone also cannot show that the writer needed both sheets.
* The intervals resample complete documents with 10,000 paired draws. They are individual intervals. Correlated comparisons and prior work on these PDFs limit interpretation. No retrieval route met the automatic-use requirement.

## Cost and repeatability

The [encoder](vectors.json) reused 2,134 matching page vectors and spent 389.18 seconds on the other 1,143. Searching all 279,837 pairs for picture questions took 51 ms on one CPU after indexing. This cost excludes the image encoder. Exact ranking of the quantized vectors agreed with exhaustive enumeration. Compared with unrounded vectors, one typed winner and no pictured winner changed. [Procedure and checks](rank.json) · [Lean audit](kernel.json)

The [writer](write.json) made 849 calls for 1,233 requested views by reusing byte-identical inputs within a question. Median production time was 1.64 seconds after loading. The board counter rose by 320.1 kJ during writing and by 81.0 kJ for the encoder stage. The two models ran serially on the same RTX 4090 D. The [verification](seal.json) replayed 519 sheet images and 5,066 answer decisions before scoring. The [recount](check.json) checks locations, answers, document weights and uncertainty. Individual page images, answers and reference keys stay local.
