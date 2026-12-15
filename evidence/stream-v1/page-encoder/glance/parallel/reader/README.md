# One passage, three readings

[誰把第一張照片放進了相冊？](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=traditional&compare=1) · [Which boat carried the mail?](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=en&sample=ferry&compare=1) · [A missing digit](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=river&compare=1) · [Offline HTML](../../../../../../docs/bilingual.html)

Ask 誰把第一張照片放進了相冊？ and inspect the highlighted cells. Swap 小周 and 小李 in the passage. The middle reader follows the name. Hide the question and it picks 三張照片. That last intervention removes question measurements and cross-field equality cues. Length and position remain visible.

[![Three answers to the same question about the first photograph](traditional.png)](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=traditional&compare=1)

## What the page does

Type text, supply EquiSymbol token IDs or UTF-8 bytes, draw individual cells or drop in a picture. Question and passage share a 960-cell budget. An answer spans at most 96 cells. Check the cells and their order before reading unfamiliar layouts. A network reads the question and passage and chooses a contiguous interval in the passage. The selected pictures are the answer. The optional text projection can lose shapes, including drawings that have no keyboard equivalent. Save the answer strip as a PNG. Use a glyph sheet to feed the pictures into another question.

The single HTML file includes the renderer, WebAssembly code and three sets of single-precision weights. One **381,666-parameter** network runs for the selected answer. Turning on comparison runs the other two separately. Each card retains its own answer, even when they disagree. Saving the file locally lets the page run offline. Installed typefaces can affect the result.

The [training comparison](../) explains the three models. Original is the starting checkpoint. More adds questions that include traditional Chinese passages. Together also trains on the relationship between two prints. More opens first because of its development result. Its correct count was 258/606 on the first print and 52/606 after changing the passage typeface. On 498 English MLQA questions it returned 149 exact spans against 251 for the larger reader. The page always selects an interval when a passage is available, even if the passage lacks an answer.

## Examples in Chrome

The passages were written for the interface. The table retains all six examples. The [browser log](browser.json) also records the exchange, erasure, restoration and narrow-screen views. These cases illustrate behaviour and carry no weight in the evaluation.

| Example | Original | More | Together |
|---|---|---|---|
| [Photo album, traditional](traditional.png) | 小 | 小周 | 回到學校以後 |
| [Photo album, simplified](zh.png) | 小 | 小周 | 回到学校以后 |
| [Library by the river](river.png) | 一九二三年 | 九二三年 | 九二三年 |
| [English album](en.png) | Tom | Tom | Tom |
| Orbit | Moon | the Sun. The Moon | the Sun. The Moon |
| [Mail boat](ferry.png) | Willow | Willow | Willow |

The year shows why inspecting the source matters. The two continuations both drop the leading 一. In the orbit example they run across a sentence boundary. The larger number of training passages helped on average in one collection and did not prevent either error.

## Checks on the shipped code

The [numerical replay](numerical.json) used the original pictured inputs for 6,752 conditions per checkpoint, including 2,835 with question information removed. Across **20,256** calls the WebAssembly and training implementations returned identical locations and answer pixels. The test compared 646,884,261 candidate scores. Every winning margin exceeded the observed range of score changes for its request. The largest absolute score difference was 0.000275. This tests execution fidelity. The held-out questions were used in the earlier study.

| Weights | Matching locations and pictures | Median, ms | 95th percentile, ms |
|---|---:|---:|---:|
| Original | 6,752 | 9.06 | 22.22 |
| More | 6,752 | 9.37 | 23.06 |
| Together | 6,752 | 9.16 | 22.64 |

These are one-core Node WebAssembly times on prepared measurements. Image preparation, interactive drawing and display add time. The separate Chrome 158 test on the offline file covered 15 comparison states and 19 interface checks, including [bytes](code.png), [an inserted drawing](draw.png), [a picture](photo.png) and [mobile width](compare-narrow.png).

The [plan](scope.md), [build record](build.json), [builder](../../../../../../radial/build_bilingual.py), [numerical checker](../../../../../../research/check_bilingual.py) and [interface checks](../../../../../../research/check_bilingual_ui.py) identify the inputs and replay procedures. The offline file contains the authored examples. Benchmark passages remain outside the download.
