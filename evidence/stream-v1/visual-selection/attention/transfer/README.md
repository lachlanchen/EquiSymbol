# Quoting a page without a character inventory

[Use the reader](../../../../../models/glyph-stream/reading/interval/) · [Design](design.md) · [Scores](result.json) · [Independent recount](verification.json) · [CPU replay](processor.json)

An English question and its passage went through the visual selector twice. First the interface drew them from keyboard input. Then a separate process received only the two sheets of pixels. The answer had the same location, dimensions, colors and probability both times. A Chinese question produced a second short quotation. These two examples illustrate the interface. We wrote the questions after assessment and gave them no weight in the comparison.

| Question | Original answer pixels |
| --- | --- |
| What passes between Earth and the Sun? | ![Moon](examples/solar-answer.png) |
| 长江流入哪里？ | ![东海](examples/river-answer.png) |

[Source pictures, questions, image answers and hashes](examples/commands.json). In this path the camera produces a descriptor and thumbnail for each rectangle. The selector compares the ordered pictures and returns a start and length. A protected address retrieves the original cells. The system can reproduce a sign that has no entry in a font. Copying a mark gives no assurance that the model knows what it means.

## What did language supervision add?

We trained four predictors from the same initialization on 67,442 labelled requests. All used 433,430 presentations, 270,989,925 glyph positions and 13,575 updates. One network learned just from correct intervals. Two also learned to predict where the native model or Qwen looked in an estimated reading, using 160 or 448 attention maps respectively. The fourth learned the same Qwen maps rotated by half the passage. Only the training objective sees those maps. The compared networks have the same weights by shape at inference. No language model, character posterior or auxiliary head is needed to select the pictures.

On the 172 articles introduced in the [attention comparison](../), the two questions per article shared the same mixed page. Each count below requires an exact interval at an accepted location. The last column counts Chinese articles on which both answers were correct.

| Inference path | EN /192 | Both /96 | ZH /152 | Both /76 |
| --- | ---: | ---: | ---: | ---: |
| Earlier visual reader with character features | 65 | 12 | 14 | 1 |
| Earlier reader with native attention | 100 | 24 | 30 | 4 |
| Earlier reader with Qwen attention | 120 | 38 | 31 | 3 |
| [Positions alone](fit-alone.json) | 61 | 10 | 8 | 0 |
| [Learn native attention](fit-native.json) | 66 | 9 | 10 | 0 |
| [Learn Qwen attention](fit-partner.json) | 66 | 10 | 15 | 0 |
| [Learn displaced Qwen attention](fit-shifted.json) | 65 | 11 | 15 | 0 |

The predicted Qwen maps gave no reliable gain. Relative to positions alone, the difference on English articles with both answers correct was zero percentage points (paired 95% interval −3.13 to +3.13). Against displaced maps the difference was −1.04 points (−4.17 to +2.08). Both Chinese contrasts were zero with no successes in either arm. All four required positive lower bounds failed. Results also varied by print. On the ordinary print view, the Qwen-supervised reader answered 53 English and 11 Chinese questions exactly. On the typed view it answered 73 and 18.

The separate [deployment rule](design.md) permits a small option. Of the two candidates within three percentage points of the previous visual selector in each measure, the Qwen-supervised network had 81 exact answers and the displaced network had 80. Model selection used these cases. They cannot establish an advantage on new material. The option still misses 263 of 344 questions and must select a passage even when none is correct.

## Cost and preservation

The 919,842-parameter selector and 908,352-parameter camera occupy 7,339,904 bytes of weights. They require 4.22 times fewer scalar entries than the earlier visual path with 7,719,974 learned and fixed entries. That comparison includes the earlier visual reference bank. It excludes fonts, the input document splitter, the optional text encoder, application code and library costs. On one CPU thread the isolated process reached the first complete result in 3.22 s. Median end-to-end latency from framed images was 542 ms across 344 requests. Peak RSS was 1,038,256 KiB.

All 344 CPU locations agreed with batch inference. Replacing one glyph inside each selected answer with a new anonymous drawing and running the model again left 245 intervals unchanged. The answer still contained the drawing in 147/192 English and 132/152 Chinese trials. The other 65 requests moved the selection away from it. None of those changes edits the source. Across four models and all printings the [recount](verification.json) checked 398,691,480 legal intervals and 244,503 returned cells in 12,312 replies.

The original [roster](../material.json) took 26.2 s to prepare. The earlier [camera observations](../observation.json), [native maps](../native-heads.json) and [Qwen maps](../partner-heads.json) took 121.8, 98.3 and 639.3 s. We reused those measurements. The four new jobs took 237.9, 263.1, 649.0 and 316.6 s on a single RTX 4090 D. The [joint emission run](freeze.json) took 118.3 s. The earlier backbone and camera training costs are separate.

[Attention objective and checks](method.md) · [Five formal results](../../../theory/stream-attention-transfer.json) · [Case counts](questions.jsonl.gz) · [CPU decisions](processor.jsonl.gz)
