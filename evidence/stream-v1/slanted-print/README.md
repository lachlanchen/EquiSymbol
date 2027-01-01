# Ask a question about tilted print

[Open the reader](https://lachlan.lazying.art/EquiSymbol/read-angle.html) · [Picture and glyph files](../../../docs/read.md) · [Study design](protocol.md) · [What the geometry guarantees](geometry.md)

Give the reader a paragraph and a question, each as a picture or text. It estimates the direction of each picture independently. Select **Find answer**, then **Save both · EQR** to keep both the original cuts and the model’s reading. **Use as passage** feeds those glyphs back into the reader. For a full transcription, leave the question empty. Check the original page, especially the first and last marks of a quote.

[![The Chinese reader choosing a library name on two differently tilted inputs](examples/desktop-zh.png)](https://lachlan.lazying.art/EquiSymbol/read-angle.html)

The pictured question asks where the readers meet in the morning. The model returns 海滨图书馆. A new question about the afternoon gets 市博物馆 on the same image. Try reopening the [first saved strip](examples/desktop-zh.eqr) and [second strip](examples/desktop-zh-second.eqr). The first cut includes some neighbouring ink and the final cut clips part of a character. A strip preserves exactly what the camera selected. Its boundaries can be wrong.

## Reading direction

A single angle makes all the difference on these printed paragraphs. We skewed each page and each question by separately assigned rotations from ±1.5° to ±7.5°. The model had to find one answer among the marks on the page. It received no rotation label. The tests reuse SQuAD and CMRC development articles from the [earlier comparison](../open-reading/). The paragraphs were held out of supervised fitting. Pretraining exposure is unknown. Both questions about each of 48 articles per language are scored. These are artificially rotated pictures of real language.

| Reading method | English exact /96 | Chinese exact /96 | Both questions right /48, English | Both right /48, Chinese |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 0 | 3 | 0 | 0 |
| Given the rotation | 78 | 61 | 31 | 22 |
| Estimated from ink | 78 | 62 | 31 | 23 |
| Estimated, other question | 0 | 0 | 0 | 0 |

Giving the model the true angle is a geometric reference. It does not guarantee perfect sampling. Automatic correction gained 78 exact replies and lost none in English. In Chinese it gained 60 and lost one. Paired 95% intervals over articles for the change from untreated print were +74.0 to +88.5 and +50.0 to +71.9 percentage points. The estimator came within half a degree on 96/96 passages and 190/192 questions. Page character error fell from 83.35% to 0.03% in English and from 78.87% to 1.19% in Chinese. Exact means equality after the published language-specific normalization.

No change in direction was selected on any of 768 upright inputs. We verified the unchanged computation path and reused 508 earlier answers. Rerunning four upright controls returned the same intervals and pixels. This preserves the earlier 202/256 English and 164/256 Chinese exact scores. The scan comparison below tests a harder and different condition.

## Real receipts

On 51 actual [SROIE](https://arxiv.org/abs/2103.10213) training scans in an earlier held-out vendor study, we compared all the letters and digits to the supplied annotations in their original order. A page beyond the camera's 16-megapixel limit counted as a deletion of the full label in both conditions. Seven pages exceeded that limit. Of the remaining 44, three improved, three worsened and the rest tied. Pooled character error went from 85.22% to 84.25%. The mean per-page reduction was 0.89 percentage point, with a vendor interval of −0.49 to +2.73. Order in the labels is an imperfect reading-order reference. This reader is unreliable on full receipts.

## What runs locally

The camera measures how dark pixels concentrate by row, checking disjoint columns before applying a whole-pixel shift. A [short proof](geometry.md) gives the inverse map into the original picture. All weights are unchanged. The added worker code occupies 4,541 bytes. Model download is shared with the [original reader](https://lachlan.lazying.art/EquiSymbol/read.html). Median direction search and alignment on one CPU took 27.6 ms per English paragraph and 32.9 ms per Chinese paragraph. Median complete requests with both images first read took 1.11 and 1.81 seconds. These measurements use the trial pages and their lengths.

* [Inputs](reservation.json), [generation](outputs.json), [physical verification](verification.json), [accuracy and timing](score.json), [independent recount](audit.json) and [browser checks](browser.json).
* All 1,180 successful response visits were checked against the selected input rectangles and the predicted layer, including 46,115 marks. This total includes reused upright controls and repeated visits. There were 14 over-limit refusals across the two receipt runs.
* The inline offline file was opened in an emulated phone viewport with no network requests. Four research responses in the browser matched the archived glyph files on desktop and again offline. The two authored library examples were used during development. They illustrate operation. They contribute no test scores. [English example](examples/desktop-en.png) · [Chinese phone view](examples/phone-zh.png).

The original release processing retained all 51 scan cases after a preliminary transport check caught the seven large pictures. During verification we distinguished the old upright condition name from the new names and converted a numerical Boolean to JSON. Neither correction changed the closed readings, crop geometry or held scores.
