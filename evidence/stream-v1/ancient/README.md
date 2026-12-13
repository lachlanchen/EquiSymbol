# From an old page to a stream of glyphs

An automatic camera read 96 original scans from 48 books in [AncientDoc](https://aclanthology.org/2026.findings-acl.1438/), two from each book. Character error per book fell from 1.035 to **0.465**. Every extracted glyph retained its source pixels. No page was transcribed exactly. In a separate experiment, replacing the page with the other one in the book made little difference to the accuracy of free answers. A screen that shows a correct-looking drawing can conceal a very poor reading.

## Which page, which pixels?

The [source audit](roster.json) fixes eligible rows in a [particular revision](https://huggingface.co/datasets/ByteDance/AncientDoc/tree/149c447ebff66792cee28e02000682820858f17b). It uses distinct original image bytes, two pages per title and the first eligible question per page. This is a local subset with our [own allocation and tests](plan.md). Development used 12 books. A separate 48 were set aside. The first comparison used neither manuscript titles nor questions to locate the letters.

The [detector](fit.json) learns from 49,152 simulated page fragments with 680,725 labelled sites. It has 106,917 parameters and trained in 1,444 seconds on one CPU core. A detection identifies a centre and scale in the original image. The system groups cells into columns and reads each column downwards. A separate recognizer can propose a spelling on each rectangle. It never paints the proposal over the original. [Geometry](cells.md) · [Decoder](decoding.md) · [Illustrated camera](../../../radial/stream_old_print.py)

| Reader on the 96 scans | Character errors per reference character, mean across books | Same measure with pages exchanged |
|---|---:|---:|
| Earlier camera | 1.0346 | 1.0681 |
| Column reader with CTC | 0.5003 | 1.1402 |
| Same crops with visual exemplars | 0.4168 | 1.1392 |
| Automatic choice of columns or prior camera | 0.4653 | 1.1360 |

Scores include insertions and can exceed one. Character errors use NFKC with whitespace removed. The exemplar reader improves on CTC in 47 of 48 books, a mean reduction of 0.0835 (95% paired interval 0.0691 to 0.0978). Pooling edits instead gives 11,689/25,878 for exemplars and 13,659/25,878 for CTC. The automatic route applies the new reader to 87 pages and the earlier camera to nine, improving on 84 pages and worsening on three. The paired gain over the earlier camera is 0.5693 (0.4946 to 0.6419) per book. [Routing errors and controls](routing/) · [Actual camera replay](routing/camera.json) · [CTC results](result.json) · [Exemplar results](reading/result.json)

In the column trial the preselected column procedure recovered all 26,444 distinct extracted rectangles, totalling 32,080,767 RGBA pixels, through each of the two visual channels. The automatic route retained 24,857 original cells on its column branch. These counts start after segmentation. They cannot measure missed letters, incorrect splits or merged strokes.

### How an untrained sign can receive a name

The [new encoder](reading/fit.json) embeds an image in 128 dimensions. A name can be added by supplying examples at inference. Training held out 1,360 of 21,760 identities and both query fonts. The [unseen-identity comparison](reading/letters.json) searched a bank including labelled examples of the withheld identities from other faces. It retrieved 2,117 of 2,119 real font queries versus 1,717 for direct comparison. Identity-weighted gains were 15.59 percentage points (14.19 to 17.02). Assigning the names to the wrong entries left zero correct. The [independent recount](reading/letter-recount.json) recovered the same two errors. Isolated letters lack most of the difficulties of a scan. The bank is necessary to give them names.

The encoder cost 908,352 parameters plus 2,611,200 training-only classifier parameters. Fitting took 364 seconds on one 4090 D for 10,485,760 samples. Encoder and mean vectors occupy 3,654,024 and 11,141,208 bytes. The vectors for all names count towards deployment. See the [held letter design](reading/plan.md), [faces and sources](reading/sources.json) and [geometry](reading/geometry.md).

### Computing the CTC decision

For a single sign the admissible path is one nonempty run of the sign with blanks before and after it. Bound the total admissible probability of every member in each group of signs, allowing every still-unknown within-group factor to be one. Skip a group only when the bound is **strictly** below the incumbent. [Lean proof](../../../research/formal/StreamOneRun.lean) · [Enumeration](enumeration.json)

On 512 development cells with three views this opened 2.29% of groups with no changed winners or missed runners-up. The scoring step took 0.241 seconds versus 13.240 for dense scoring. Feature extraction added 2.300 seconds in either case. The large ratio for this step alone does not describe scanning or language generation.

## Does the reading answer a question?

The [second comparison](questions.md) used the original column **CTC** reading. The additional font matcher and automatic page classifier were not deployed in these questions. The compact model saw the projected reading as an image turn. The separate Qwen3-VL-2B partner saw the photograph, a grid of the original cells, the reading, or all three. No library entries, corrections or examples were inserted. The three views together take more context than one. Each system had 128 steps and a separate question-only baseline. Exact match requires the full reference and a natural end. The table gives mean character n-gram F2 with zero credit for answers missing an end, including all 96 pages per row.

| Input | Stops | Right page | Exchanged page |
|---|---:|---:|---:|
| Compact, original camera | 89 | .0426 | .0449 |
| Compact, column reading | 70 | .0236 | .0246 |
| Compact, question alone | 95 | .0665 | — |
| Partner, photograph | 90 | .0949 | .0983 |
| Partner, original cells | 87 | .0851 | .0883 |
| Partner, column reading | 83 | .1158 | .1129 |
| Partner, all three | 80 | .0918 | .0952 |
| Partner, question alone | 92 | .1139 | — |

The compact model shortened two column readings, retaining 32,782 of 32,923 positions, and one earlier reading. All column grids fit the partner's budget. Neither primary condition beat exchange. Paired differences were −.0011 (−.0076 to .0058) for compact and −.0033 (−.0163 to .0095) for the combined partner. No arm produced an exact stopped answer. Character overlap cannot settle semantic correctness. The new optics qualify for inspection. Improved answering remains unproved.

With the published **answers supplied**, comparing how probable they are under the two page assignments gave 33 correct pairs out of 48 with the column reading and 23 with the old reader. There were no ties. Across 8,343 answer positions the compact model used 3.0322 nats per position with columns, 3.0748 with exchange and 2.9781 without a page. Detecting which page fits an answer better does not suffice to write it.

A separate [recount from raw bytes](questions/recount.json) reproduced the 1,344 outputs' grades and nine intervals. As an additional diagnostic, none of the 96 original references was a contiguous string in its own **publisher transcript**, even with whitespace removed and NFKC normalization. The median longest shared span was three characters. Only 2,043 of 8,110 reference positions had their character anywhere on the corresponding transcript, allowing unlimited reuse. No traditional-to-simplified conversion was applied. The bound concerns literal copying. Paraphrase and factual support require other checks. On the first page a key character in the question was misread in the column sequence. The compact model repeated a clause until its budget expired. The partner offered conflicting explanations across the views.

[Request hashes](questions/requests.json) · [Free emission](questions/answers.json) · [Assessment](questions/result.json) · [Recount code](../../../research/recount_stream_ancient_qa.py)

Free emission on one RTX 4090 D took 1,546 seconds with 6.09 GB peak device allocation. Supplied scoring and reconstruction used one CPU core for 497 seconds. No held answers entered training. The scans and all individual transcripts, references, replies and measurements remain local.
