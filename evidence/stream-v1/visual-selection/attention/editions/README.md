# Can an answer preserve a drawing that the reader misnames?

On 192 English questions the [language-assisted selector](../design.md) with Qwen attention returned 76 correct answers when ordinary letters were replaced by hand-drawn forms. In 49 correct answers the reader **misidentified at least one of the replaced letters inside the answer**. A system that typesets the estimated spelling would lose the original drawing. The selector can use the context, pick endpoints and pass the original pixels straight through.

The same strength has a limit. Selecting the wrong interval still returns a perfect copy of the wrong part of the page. With the native language model, the change from mixed print to handwriting cost 65 correct answers on this English set, a loss of 33.85 percentage points (95% paired interval 26.56 to 41.15).

## Two questions per article

| Language and page | Visual selector | Native attention | Qwen attention |
|---|---:|---:|---:|
| English mixed | 65 (12) | 100 (24) | 120 (38) |
| English handwriting | 52 (6) | 35 (4) | 76 (16) |
| English unrelated writing | 56 (8) | 21 (2) | 68 (11) |
| Chinese mixed | 14 (1) | 30 (4) | 31 (3) |
| Chinese historical forms | 9 (1) | 21 (4) | 33 (5) |
| Chinese unrelated writing | 7 (0) | 28 (4) | 32 (3) |

Entries count exact returned images on 192 English and 152 Chinese questions. Parentheses count articles with both answers correct out of 96 and 76. These are the same articles under three printings. [The assigned substitutions](sources.json) affect every article and use 2,970 distinct drawings across both interventions. No drawing matched a calibration mark among 130,066 training-font images. An unrelated printing assigns a different class consistently within each article, including the pictured questions. Chinese performance with Qwen attention changed by only −0.66 points between historical and unrelated forms (95% interval −5.92 to 3.95). The ability to point does not establish an understanding of historical usage.

In English the written forms come from [EMNIST ByClass](https://www.nist.gov/itl/products-and-services/emnist-dataset) ([Cohen et al.](https://arxiv.org/abs/1702.05373)). The Chinese forms come from [Hanziyuan, EvoBC and OBIMD](../../../heritage/inventory.json). The 91 English and 50 Chinese articles with an answer that required a replacement passed the minimum for inspection. The application check required at least one exact reply containing a changed mark on 16 articles per language. All three selectors fell short in Chinese, with 3, 7 and 14 such articles respectively.

The [design](design.md), [predictions receipt](freeze.json), [question outcomes](questions.jsonl.gz) and [paired results](result.json) include all editions. We recovered all 2,064 image answers across the two changed editions with 38,903 returned marks and checked 78,064,920 candidate spans. The [next experiment](recognition/design.md) asks which errors can be corrected by learning from other writers.
