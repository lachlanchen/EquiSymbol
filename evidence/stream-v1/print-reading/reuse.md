# A wrong number, then the right result from the same picture

[All six requests](single/answers.json) · [Chosen before generation](single.md) · [English browser](single/1/browser.png) · [Chinese browser](single/2/browser.png) · [96 pictures](individual-score.json)

There are three shelves of eighteen books each. Seven books are out on loan. The second example asked in Chinese how many remain.

![The altered print used as input](single/2/altered-photo/question.png)

**With the photo alone** the reader wrote the right calculation and got the result wrong.

![Complete original photo answer](single/2/altered-photo/answer.png)

**With the learned choice** the camera picked its own reading of the marks. The same writer produced the following answer.

![Complete original answer after choosing the proposed marks](single/2/altered-choice/answer.png)

The result is 47. The answer still includes working despite the request for digits alone. Compare the [proposed glyphs](single/2/altered-photo/question/proposed.eqg), the [original cuts](single/2/altered-photo/question/crops.eqg), the [reused marks](single/2/altered-marks/question.png) and the [final stream](single/2/altered-choice/answer.eqg). The altered print got no keyboard transcription.

## Questions outside the benchmark

Six authored prompts help inspect the system. They were fixed in advance, with two arithmetic problems, two translations, a science question and a request about the historical shape of a Chinese character. Open a link to see the original answer.

| Request | Keyboard | Photo | Marks | Choice |
|---|---|---|---|---|
| [Bus seats](single/1/altered-photo/question.png) | [Typed](single/1/typed/answer.png) | [Image](single/1/altered-photo/answer.png) | [Reused](single/1/altered-marks/answer.png) | [Selected](single/1/altered-choice/answer.png) |
| [Shelf count](single/2/altered-photo/question.png) | [Typed](single/2/typed/answer.png) | [Image](single/2/altered-photo/answer.png) | [Reused](single/2/altered-marks/answer.png) | [Selected](single/2/altered-choice/answer.png) |
| [Chinese to English](single/3/altered-photo/question.png) | [Typed](single/3/typed/answer.png) | [Image](single/3/altered-photo/answer.png) | [Reused](single/3/altered-marks/answer.png) | [Selected](single/3/altered-choice/answer.png) |
| [English to Chinese](single/4/altered-photo/question.png) | [Typed](single/4/typed/answer.png) | [Image](single/4/altered-photo/answer.png) | [Reused](single/4/altered-marks/answer.png) | [Selected](single/4/altered-choice/answer.png) |
| [Photosynthesis](single/5/altered-photo/question.png) | [Typed](single/5/typed/answer.png) | [Image](single/5/altered-photo/answer.png) | [Reused](single/5/altered-marks/answer.png) | [Selected](single/5/altered-choice/answer.png) |
| [Historical form of 木](single/6/altered-photo/question.png) | [Typed](single/6/typed/answer.png) | [Image](single/6/altered-photo/answer.png) | [Reused](single/6/altered-marks/answer.png) | [Selected](single/6/altered-choice/answer.png) |

The last answer illustrates an unresolved failure. The reader invents a component analysis of 木. It has no source page in this example. Retaining the precise form of the question is insufficient evidence for the answer. None of these examples is included in the accuracy counts.

The six typed requests gave the same answer, underlying mark decisions, feedback and stop when reloaded from the anonymous glyph packet or supplied as model token IDs. In the browser we sent the first two questions by typing, as altered pictures and through their proposed glyphs. All six calls reproduced the corresponding library records.

## Individual calls

In the [primary comparison](README.md) the writer answered batches. Here we made 384 single requests in rotating order. Each condition used the first 16 questions per group in the original fixed order, both prints per question. We include loading the picture, reading, generating the complete reply and exporting its files. The clock starts after the model is ready.

| Presentation | Images correct / 96 | Both / 48 | Same output as batch / 96 | Time, s | Median, ms |
|---|---:|---:|---:|---:|---:|
| Photo without the line reader | 40 | 18 | 61 | 42.19 | 297 |
| Photo with cuts saved | 40 | 18 | 61 | 65.35 | 543 |
| Photo and marks | 41 | 18 | 62 | 66.53 | 506 |
| Learned choice | 68 | 32 | 62 | 78.20 | 668 |

Running the line reader while keeping the original photo as input preserved all 96 individual replies. The learned choice used 59 proposed readings, 27 joint presentations and ten photographs. It completed 91 answers within the allotted steps. It passed both prints of seven English problems, ten Chinese problems and fifteen science questions. That compares with three, one and fourteen on Photo. Batched and single execution can differ. The comparison is repeated evidence on 48 questions.

A single RTX 4090 D served all trials. Peak device allocation reached 4.10 GiB. The writer uses 2,127,532,032 shared backbone parameters, a 6,225,920-parameter local update and the 16,205-parameter page detector. Reading the marks also uses the 4,044,182-parameter optical network. Choice uses the small selector trained on separate questions. The [installation test](../print-transfer/) evaluates the selector with the downloadable language weights.

[Raw file hashes and measurement](individual.json) · [Individual scoring](../../../research/print_reading/single.py) · [Browser verification](../../../research/print_reading/live_examples.py)
