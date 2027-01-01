# Reading museum websites in English and two Chinese scripts

The reader found 11 of 16 English answers, 14 of 16 simplified Chinese answers and 10 of 16 traditional Chinese answers in real website screenshots. Giving it the wording directly recovered three, one and three answers respectively. Changing either the image or the question erased all exact matches to the original answers.

**[Open the reader](https://lachlan.lazying.art/EquiSymbol/read.html)** · [Measured reading on held-out prints](../open-reading/) · [Screen protocol](protocol.md) · [Capture and corrections](capture.md) · [Addresses and questions](reservation.json) · [All 192 decisions](accuracy.jsonl.gz)

## A paragraph from a publisher

The browser displayed each of the eight pages below in three editions. We selected a complete paragraph at 720 CSS pixels and captured it at double resolution. We inspected every screenshot and wrote two questions per image. Each question had a short answer in the paragraph. We fixed all 48 questions, accepted alternatives and article controls before the first reading. These are authored questions about particular texts. The eight topics across editions share material.

| Page | English | Simplified | Traditional |
|---|---|---|---|
| Hong Kong Museum of History | [EN](https://hk.history.museum/en/web/mh/about-us/introduction.html) | [SC](https://hk.history.museum/sc/web/mh/about-us/introduction.html) | [TC](https://hk.history.museum/tc/web/mh/about-us/introduction.html) |
| Hong Kong Museum of Art | [EN](https://hk.art.museum/en/web/ma/about-us.html) | [SC](https://hk.art.museum/sc/web/ma/about-us.html) | [TC](https://hk.art.museum/tc/web/ma/about-us.html) |
| Hong Kong Space Museum | [EN](https://hk.space.museum/en/web/spm/about-us.html) | [SC](https://hk.space.museum/sc/web/spm/about-us.html) | [TC](https://hk.space.museum/tc/web/spm/about-us.html) |
| Hong Kong Science Museum | [EN](https://hk.science.museum/en/web/scm/about.html) | [SC](https://hk.science.museum/sc/web/scm/about.html) | [TC](https://hk.science.museum/tc/web/scm/about.html) |
| Hong Kong Heritage Museum | [EN](https://www.heritagemuseum.gov.hk/en/others/about_us.html) | [SC](https://www.heritagemuseum.gov.hk/sc/others/about_us.html) | [TC](https://www.heritagemuseum.gov.hk/tc/others/about_us.html) |
| Hong Kong Railway Museum | [EN](https://hk.heritage.museum/en/branch_museum/railway.html) | [SC](https://hk.heritage.museum/sc/branch_museum/railway.html) | [TC](https://hk.heritage.museum/tc/branch_museum/railway.html) |
| China trade art | [EN](https://hk.art.museum/en/web/ma/collections/china-trade-art.html) | [SC](https://hk.art.museum/sc/web/ma/collections/china-trade-art.html) | [TC](https://hk.art.museum/tc/web/ma/collections/china-trade-art.html) |
| Chinese painting and calligraphy | [EN](https://hk.art.museum/en/web/ma/collections/chinese-painting-and-calligraphy.html) | [SC](https://hk.art.museum/sc/web/ma/collections/chinese-painting-and-calligraphy.html) | [TC](https://hk.art.museum/tc/web/ma/collections/chinese-painting-and-calligraphy.html) |

In every condition we typed the question. The page was a screenshot, its original text or the following page image in the same script, cycling at the bottom of the table. The fourth condition scored the response to the other question on the same picture against the original target. We preserved all accepted answers exactly as written by the sites. The scoring rule normalizes punctuation and case and drops English articles. The local reader received the images without the URL, source text or answers during visual reading. No screenshot, paragraph or reference was added to the model. The check for identical task training questions or shared 47-character normalized runs found 0 matches. Earlier language pretraining exposure is unknown.

| Script | Input | Exact | F1 | Both questions | Refused | Image gains / losses | Median s |
|---|---|---:|---:|---:|---:|---:|---:|
| English | Page image | 11/16 | 0.832 | 3/8 | 0 | — | 0.82 |
| English | Typed | 14/16 | 0.931 | 6/8 | 0 | 0 / 3 | 0.20 |
| English | Displaced page | 0/16 | 0.000 | 0/8 | 0 | 11 / 0 | 0.84 |
| English | Other question | 0/16 | 0.028 | 0/8 | 0 | 11 / 0 | — |
| Simplified Chinese | Page image | 14/16 | 0.987 | 6/8 | 0 | — | 0.49 |
| Simplified Chinese | Typed | 15/16 | 0.996 | 7/8 | 0 | 0 / 1 | 0.15 |
| Simplified Chinese | Displaced page | 0/16 | 0.269 | 0/8 | 0 | 14 / 0 | 0.48 |
| Simplified Chinese | Other question | 0/16 | 0.194 | 0/8 | 0 | 14 / 0 | — |
| Traditional Chinese | Page image | 10/16 | 0.763 | 3/8 | 0 | — | 0.52 |
| Traditional Chinese | Typed | 13/16 | 0.902 | 5/8 | 0 | 0 / 3 | 0.19 |
| Traditional Chinese | Displaced page | 0/16 | 0.207 | 0/8 | 0 | 10 / 0 | 0.52 |
| Traditional Chinese | Other question | 0/16 | 0.179 | 0/8 | 0 | 10 / 0 | — |

Gains and losses compare an intact screenshot against the indicated condition on the same questions. F1 counts English words or Chinese characters. The other question reuses an existing response. Eight of sixteen aligned questions were exact in all three editions from pictures, compared with twelve from text. These are aligned observations, so the three columns do not provide three independent replications. Each clears the [preset demonstration criteria](protocol.md). The sample is small and covers clear, horizontal, single-column type.

## Where the picture changes the answer

| Script | Edits / characters | Error rate | After normalization and removing spaces | Adjusted error rate |
|---|---:|---:|---:|---:|
| English | 73 / 3533 | 2.07% | 68 / 2951 | 2.30% |
| Simplified Chinese | 44 / 962 | 4.57% | 21 / 957 | 2.19% |
| Traditional Chinese | 127 / 961 | 13.22% | 119 / 957 | 12.43% |

The reader missed more characters on traditional Chinese pages. Its transcriptions also include spaces where the publisher broke a line. Normalization has a larger effect on the simplified Chinese results. These rates count each original screenshot once. A transcription error outside the selected interval need not change the answer.

[One processor](outputs.json) loaded the reader in 0.87 seconds. Its 144 serial inferences took 66.95 seconds plus 1.53 seconds for reading back the saved files. Every answer could be used again. We verified both layers and all 1,866 returned marks, including 1,491 cuts checked against the unedited screenshots. This verifies what the file kept. The model can still choose the wrong text. A [separate recount](check.json) decoded both layers and recovered all 192 decisions in the [score report](result.json).

The images, publisher text and raw replies are held locally. The public record includes the questions, page addresses, selection and output hashes, measurements and scores. For the code see [the capture, model and verification programs](../../../research/museum_screens/).
