# Reading one article in three editions

How often does the model follow the answer when it moves? The public 8B model and the same network with the 81,920-coefficient Plane update both solved **488 of 576 questions** in two different orders. Requiring both questions, both orders and all three editions reduced Plane's success to 55 of 96 articles.

[Belebele](https://arxiv.org/abs/2308.16884) supplies aligned readings. We kept the English, simplified Chinese and traditional Chinese versions as published. Of 488 links, 178 appeared in earlier evaluation panels. Forty-eight more lacked the required matched questions. We selected 96 of the 262 eligible links under the [protocol](protocol.md) and [screening rule](method.md). Pretraining exposure is unknown. The experiment tests four-choice reading of rendered text, with no supplied answer prefix or restriction of the model vocabulary.

## What the reader wrote

The page and the question with four options arrive as pictures. The expected reply is a single letter and a natural stop. Reverse presents the choices in reverse order and labels them A to D again. Both counts questions right in both orders. Whole counts articles with both questions right in both orders in that edition. Exchange substitutes a different article. Typed retains the passage picture but types the question and choices. Both controls keep the original order.

| Reader | Edition | First | Reverse | Both | Whole | Exchange | Typed |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | English | 173 | 177 | 170 | 76 | 66 | 178 |
| | Simplified | 164 | 166 | 157 | 64 | 81 | 171 |
| | Traditional | 170 | 165 | 161 | 67 | 81 | 169 |
| Ink | English | 174 | 176 | 171 | 77 | 101 | 178 |
| | Simplified | 163 | 167 | 156 | 64 | 83 | 171 |
| | Traditional | 168 | 167 | 162 | 67 | 84 | 171 |
| Plane | English | 174 | 176 | 171 | 77 | 104 | 180 |
| | Simplified | 163 | 167 | 156 | 63 | 87 | 171 |
| | Traditional | 168 | 167 | 161 | 66 | 82 | 170 |
| **Denominator per row** | | **192** | **192** | **192** | **96** | **192** | **192** |

All twelve choices were correct for 56 articles with Original, 57 with Ink and 55 with Plane. In 47 of the 573 questions where Plane supplied a valid letter in both orders, it chose different content after relabelling. Changes can reflect sensitivity to letters, position or both.

## A smaller update retains performance here

On the primary two-order test, Plane gained five and lost five against Original. The paired change was 0.00 percentage points (95% interval −1.04 to +1.04). It gained one and lost two against Ink, a change of −0.17 (−0.87 to +0.35). The lower bound clears the specified −3-point margin against Ink. The expected improvement over Original failed, so the joint decision is negative. Plane trains 148 times fewer coefficients than Ink. All three use the same 8,767,123,696-parameter Qwen3-VL vision and language network.

Plane gave 505 correct replies with the first layout against 273 with exchanged passages, +40.28 points (+33.85 to +46.88). The high exchanged score prevents attributing every correct answer to information on the page. Typed questions raised the first count to 521, a gain of 2.78 points (+0.69 to +5.03). All intervals resample the 96 aligned articles 10,000 times, keeping the translations, both questions, presentations and readers together.

One RTX 4090 D completed [generation](write.json) in 843.3 seconds with peak allocation of 17.58 GiB. The whole board used 236.47 kJ during measurement. [Independent replay](recount.json) checked 6,912 packets and reproduced 96 intervals within 1.12 × 10⁻¹⁶. The [source release](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b) is distributed by the Belebele authors under CC BY-SA 4.0. Article text, images and replies remain local.

[Selection](selection.json) · [Rendered inputs](data.json) · [Sealed answers](sealed.json) · [Paired results](result.json) · [Code](../../../research/parallel_pages/)
