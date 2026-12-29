# A trained reader for Chinese screenshots

Can visual examples teach a model to finish an answer from a screenshot? In 320 DuReader_vis questions, continued training improved the mean match with a human answer from **0.424 to 0.512**. The model produced 73 complete normalized matches, up from 66. It also took longer to answer. The evidence favours learning to write from the selected lines. It gives no clear reason to pass another signal about the location of individual marks.

## What the reader saw

The [native reader](../document-eye/) chose lines to magnify and supplied their original colour pixels. The writer saw the page and question as pictures, without an OCR transcript or candidate answers. It used Qwen3-VL-8B-Instruct and the earlier [Ink weights](../ink-prediction/). We fitted two low-rank updates to the last six language blocks. **Image** takes the photographs alone. **Field** also receives a centered estimate of which marks belong in the answer. [The projection](projection.md) preserves each mark's visible area and gives zero signal on a page with constant predicted relevance.

Of 11,105 training items we omitted four earlier exclusions and 1,589 answers that did not fit the 256-action limit with a stop. We used all 9,516 remaining questions (9,486 distinct pictures) and all 568,132 writing actions, including the end of each answer. We gave each answer equal weight. The frozen reader had seen these training pages. Both updates started from identical low-rank factors and used the same example order. They shared the frozen prefix and ran separate optimizers. No parameters were selected from the evaluation.

## Unassisted answers

| Condition | Ordered text F1 | Exact | Literal | Hit limit | Seconds |
|---|---:|---:|---:|---:|---:|
| Ink, frozen | 0.4244 | 66 | 47 | 0 | 1.155 |
| Image | 0.5121 | 73 | 59 | 9 | 1.760 |
| Field | 0.5123 | 70 | 58 | 7 | 1.699 |
| Field signal removed | 0.5124 | 72 | 60 | 6 | 1.635 |
| Field signal displaced | 0.5174 | 72 | 59 | 6 | 1.691 |
| Field with another question | 0.1951 | 16 | 14 | 1 | 1.344 |
| Field with another page | 0.0834 | 0 | 0 | 3 | 1.398 |

Each row covers the same 320 development questions. All questions and images are distinct. **Exact** compares normalized text. **Literal** requires the original string. F1 credits characters in a longest common subsequence, in order, with a penalty for extra or missing characters. Unfinished or invalid replies get zero. Up to 256 actions were allowed. If we stop scoring the frozen writer at its earlier limit of 96 actions, it has 64 exact answers and mean F1 of 0.4075. That shorter limit accounts for only part of the difference.

Image gained F1 on 110 questions and lost on 34. The paired mean improvement was 0.0877 (95% bootstrap interval 0.0619 to 0.1144). Ten normalized answers became correct and three became wrong. The corresponding interval for exact accuracy includes zero (0 to 4.38 percentage points). The distinction matters for a reader trying to recover a whole fact.

Field gained 0.0002 F1 over Image (−0.0119 to 0.0126). Keeping its weights while turning the signal off or shifting it by half a page grid gave similar results. Changing the source or question had a much larger effect. We used the [registered choice](protocol.md) and kept Image for application checks. Displaced Field was a diagnostic control. We drew 10,000 paired samples of questions. These intervals measure variation over questions at one initialization.

## Cost and scope

One RTX 4090 D prepared the views in 3,702 s. The paired fit took 5,025 s including loading, checks and saving, with 595 updates per arm and 17.28 GiB peak allocated. The board energy counter advanced by 1.47 MJ during the measured fit. The Image update adds 3,637,248 trainable parameters to an existing writer stack with 8,783,292,038 parameters. Field adds another 4,096. The visual reader also uses 81.93 million parameters. The low cost of adapting the model does not describe its full inference footprint.

The last column sums the mean cost of the common selection step and the condition's measured writing and output operations. The same selected images could be reused for multiple conditions. Image cost an additional 0.605 s per question over Ink (0.441 to 0.786). These figures exclude startup and the browser. Most responses still need verification. There is no test-set or broad language claim. We screened prior panels for overlap. Exposure in public pretraining cannot be excluded. We retain the original data, task weights and individual answers locally for research under the [dataset terms](../document-eye/).

[Training manifest](lessons.json) · [Fit](fit.json) · [Output checks](seal.json) · [Question contrasts](result.json) · [Independent recount](recount.json) · [Application test](application.md)

## Application

The [session replay](delivery.json) reproduced the answers, stops, decision streams and physical answer images for the first 16 sources, two glyph-only questions and one positioned input. All four frozen Ink replies were identical before and after the specialist calls. These 27 checks test restoration and separation. The 16 sources are part of the comparison above.

On a research workstation with the private local weights and the approved writer, run `tools/ilm --screenshot --check`, then `tools/ilm --screenshot`. Select **Chinese screenshot** on the [local page](http://127.0.0.1:8269/) or use `tools/ilm-read --mode screenshot --document page.png '请问讲座什么时候开始？'` in another terminal. Choose **Read a page** for the full view. The companion is required. The screenshot update is applied only to a request in this mode.
