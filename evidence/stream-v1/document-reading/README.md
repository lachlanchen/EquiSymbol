# Finding an answer on an uncut scan

Page coordinates improved the answer to a document question even when the camera returned the same marks. On 1,897 questions from documents without an identified training match, normalized edit similarity increased from 44.76 to 49.62. With a different page the reader scored 0.48. On the whole collection it matched **2,006 of 5,349** answers exactly after normalization.

The fitted reader has **17,067,273 parameters**. Its word camera and language model can return a cut from an original scan together with the corresponding working marks. The reader uses a question to select a region. The answer can start halfway through a word. A separate Walsh representation projects recognized symbols. Correcting a transmission error leaves any earlier reading error in place.

[How the camera reads](optical-results.md) · [Training](selector.md) · [Evaluation](validation.md) · [Reserved questions](reservation.json) · [Frozen outputs](freeze.json) · [Scores](result.json)

## Which part of the page answers the question?

Each of the 5,349 human questions in the [single-page DocVQA validation split](https://www.docvqa.org/datasets/docvqa) comes with an original document image. We included all 1,286 pages from 938 documents. We also set aside a comparison on 1,897 questions from 415 documents with no training match by source identifier, encoded image or decoded pixels. We kept questions from the same source together for the uncertainty estimates. We held back both sets of reference answers until all outputs had been recorded.

| Reader or condition | Exact / 5,349 | Similarity | Literal | Exact / 1,897 | Similarity | Literal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial reader | 635 | 17.66 | 566 | 224 | 18.35 | 199 |
| Flat | 1,700 | 42.80 | 1,524 | 616 | 44.76 | 542 |
| Spatial | 2,006 | 48.69 | 1,776 | 708 | 49.62 | 612 |
| Question erased | 242 | 6.40 | 232 | 68 | 5.98 | 63 |
| Page exchanged | 14 | 0.61 | 13 | 4 | 0.48 | 3 |
| Best possible spelling | 4,011 | 92.83 | 3,550 | 1,357 | 91.64 | 1,184 |

Similarity is the mean best normalized edit similarity (ANLS), out of 100. Lowercase the text and collapse whitespace. Give zero for an empty answer or a distance at least half the longer string. Exact uses the same normalization. Literal also requires the original spelling, spacing and case. An unassigned picture has a physical address but no spelling. It is kept in the score as an object marker.

The camera located words and read a picture at each address. Flat used the order and confidence of those readings. Spatial also used the centres, heights and horizontal gaps.
The [Spatial](spatial.json) and [Flat](flat.json) runs began with identical weights. Each took 67,742 updates, processed 440,472 question presentations across 825,252 windows and included 13,548 rehearsal steps. The recorded training processes took 941.56 and 948.59 seconds with 8.10 GiB peak allocation each and zero process swap. Together with the [detector and word recognizer](bundles.json), each reader has 17,067,273 parameters.

Spatial received the question as printed marks. Erasure removed their ink and retained the width. Exchange kept the question and supplied a scan from a different document. These two interventions use Spatial.

| Spatial minus | All, points [95% interval] | Disjoint | All gains / losses |
| --- | ---: | ---: | ---: |
| Initial reader | 31.04 [29.06, 33.01] | 31.27 [28.36, 34.19] | 2122 / 249 |
| Flat | 5.89 [4.66, 7.11] | 4.86 [3.00, 6.75] | 897 / 448 |
| Question erased | 42.29 [40.45, 44.18] | 43.63 [40.65, 46.63] | 2509 / 76 |
| Page exchanged | 48.08 [46.11, 50.05] | 49.14 [46.19, 52.13] | 2768 / 13 |

Intervals use 10,000 paired draws of source documents with replacement. A document drawn twice brings all its questions twice. The geometric comparison and the question and page controls were fixed before the measurements.

### What the reader could have copied

We allowed a reader with the reference in hand to try every run of up to 96 camera positions. This diagnostic includes the effects of recognition, reading order and the limit on the length of a reply. It rules out exact reproduction for 1,338 requests. Spatial missed 2,005 more where a suitable spelling occurred. Out of 100 points, 7.17 lay beyond the available strings and 44.14 were lost in choosing among them. A correct string can also occur in the wrong field.

On the earlier 512 printed requests the initial reader found 146 matching regions and Spatial found 147. These requests use physical location to measure recovery. They repeat a previous comparison.

## A fresh call on the same graphics card

We selected one question from each of 256 documents by a hash of the identifiers. We decoded the original image at the start of each call with the model loaded. Qwen3-VL-2B-Instruct also ran on the question alone. We show both raw text and text with every answer lacking a natural stop scored zero.

| Reader or condition | Exact / 256 | Similarity | Literal |
| --- | ---: | ---: | ---: |
| Spatial | 93 | 46.89 | 80 |
| 2B with page | 187 | 83.44 | 161 |
| 2B with page and stop | 187 | 83.44 | 161 |
| 2B question only | 2 | 3.88 | 2 |
| 2B question only and stop | 2 | 3.88 | 2 |

| Paired difference | Similarity, points [95% interval] | Exact, points [95% interval] |
| --- | ---: | ---: |
| 2B with page minus question only | 79.56 [74.45, 84.30] | 72.27 [66.41, 77.73] |
| Spatial minus 2B | -36.55 [-43.43, -29.61] | -36.72 [-43.75, -29.69] |
| Spatial minus stopped 2B | -36.55 [-43.43, -29.61] | -36.72 [-43.75, -29.69] |

| Reader | Parameters | Seconds | Board kJ | Seconds per exact answer |
| --- | ---: | ---: | ---: | ---: |
| Spatial | 17,067,273 | 15.24 | 1.55 | 0.164 |
| 2B | 2,127,532,032 | 190.69 | 48.33 | 1.020 |

The 2B network had 124.66 times the parameters. Its calls took 12.51 times as long. Board energy includes other activity on the card and excludes host energy. The parameter count includes the compact reader's camera. A phrase reader cannot write an arbitrary explanation.

| Registered question | Passed |
| --- | ---: |
| Positive gains over the original and both erased and exchanged controls | Yes |
| Positive gain over Flat on both populations | Yes |
| At least half exact over the full population | No |
| Earlier physical matches within the allowed loss of three points | Yes |
| Page improved the larger reader | Yes |
| Within three points of the 2B reader at the lower limits, raw and stopped | No |
| All conditions for comparable quality | No |
| Hundredfold fewer parameters at comparable quality | No |
| Hundredfold speed at comparable quality | No |

The camera had a usable exact spelling for 4,011 answers. The model selected 2,006 and missed 2,005 of them. Correcting the choice among already visible passages could therefore recover more exact answers here than correcting every case in which the target spelling was absent. This motivates studying how to distinguish different fields on one form, including when two requests use nearly the same words.

The compact reader used 0.80% of the 2B model's parameters and missed 94 more answers. The size ratio alone gives no evidence for a hundredfold saving at comparable quality. For an unfamiliar form, inspect the picture returned by the model and check the selected field.

[Mathew, Karatzas and Jawahar, DocVQA](https://arxiv.org/abs/2007.00398) · [Source archive and restrictions](protocol.md) · [Comparison model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

Only counts, measurements and checksums are public. The scans, private wording, observations, replies and fitted assets stay with the local data.
