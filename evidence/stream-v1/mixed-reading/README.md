# A diagram does not have to fit inside a line of type

[Try a mixed question](examples/) · [Chromium and Python](browser.json) · [Decision](protocol.md) · [Original MMMU paper](https://arxiv.org/abs/2311.16502) · [Validation files](https://huggingface.co/datasets/MMMU/MMMU/tree/876ce5cb130f7f7e290ce4d9984357737d4db5cf) · [Scoring](result.json) · [Independent reading of the outputs](recount.json)

Reading the writing and pictures separately within one editable stream raised the number of correct answers from **176 to 243 of 487** compared with a larger image of the whole request. Replacing the pictures cost 44 correct answers. The pictures could also come first. Putting them in their original positions gave eight fewer successes than putting them first, with a paired interval that includes zero.

## How the reader sees a question

Each input is a strip of anonymous glyphs. No text, option label or picture reference accompanies it into the reader. An exact match to the public alphabet permits a spelling. Every recovered run must reproduce the input cells, and each unknown rectangle keeps its original aspect ratio and its own visual grid. The two kinds of representation share one attention sequence. [The implementation](../../../equisymbol/visual_dialogue/mixed.py) can read text, model tokens, ordinary image bytes and editable writing together. It can still process whole pages with positions. The decoder reads back groups of emitted marks before taking its next step.

For a control, we put all the pictures first, keeping the same image tensors, the order of the images, the sequence of writing and the total number of positions. On 371 questions this actually changed the input order. On the other 116 the visual blocks were already at the front and both runs got exactly 53 correct.

## An external comparison

The 17 [subjects chosen before reading the questions](protocol.md) contain 510 validation questions. We included all 487 multiple-choice items with pictures, represented by 486 distinct question and choice strings. The other 23 were open questions. There were 532 picture placements, 23 questions with several placements and eight with pictures in their choices. We used the original words, choices and pictures and requested a single letter. The model had 48 decisions. Correctness required a complete reply containing just that letter after trimming whitespace. The study reports a subset with a specific prompt. It is not an official MMMU score. Previous exposure of the pretrained model is unknown.

| What the reader saw | Prediction update, correct | Single valid option | Untouched model, correct | Single valid option |
|---|---:|---:|---:|---:|
| Whole picture, up to 384 visual positions | 174 | 480 | 50 | 113 |
| Whole picture, up to 1,536 | 176 | 485 | 51 | 122 |
| Separate pictures in place | 243 | 476 | 159 | 247 |
| Same pictures at the front | 251 | 484 | 157 | 255 |
| Different pictures from the subject | 199 | 477 | 108 | 244 |

Both use Qwen3-VL-2B-Instruct. The first uses the [previously fitted prediction update](../visual-dialogue/). No training, calibration or label selection took place on these questions. All 4,870 generations were [sealed before grading](freeze.json). A second program [decoded the displayed packets](../../../research/mixed_reading/recount.py) and verified every answer and all 16 intervals.

| In place compared with | Gains | Losses | Paired difference, percentage points (95% interval) |
|---|---:|---:|---:|
| Whole, compact | 121 | 52 | +14.17 [9.03, 19.30] |
| Whole, larger | 119 | 52 | +13.76 [8.64, 18.89] |
| Pictures first | 23 | 31 | −1.64 [−4.52, 1.23] |
| Pictures exchanged | 86 | 42 | +9.03 [4.52, 13.58] |

These intervals use the prediction update and 10,000 paired resamples of the 486 groups. The mixed representation meets the three preregistered criteria. The proposed advantage for placement fails. The result for untouched weights has the same pattern. Exchanging a picture can change the evidence, or the alternatives themselves in an illustrated choice. It measures reliance on the supplied picture under this intervention.

**Answer format matters.** On the 475 questions where both the inline and larger whole-image presentations elicited a single valid letter from the updated model, the reader scored 243 versus 172. But in comparing the two models on the same inline images, much of the difference concerns the response format. Among the 247 questions for which both returned a valid letter the updated model got 158 correct and the untouched model got 159. Both subsets are descriptive and selected on observed replies. A formatting improvement alone cannot establish greater reasoning ability.

## Reading cost

The table gives totals on one RTX 4090 D, with the prediction update and one request at a time. The median response time is measured within an already open model. Collection includes additional bookkeeping. The energy counter covers the whole board from before the model load through collection, including setup for CUDA replay. The collection column excludes that setup and load.

| Layout | Total positions | Visual positions | Median response (ms) | Collection (s) | Board (kJ) |
|---|---:|---:|---:|---:|---:|
| Whole, compact | 182,870 | 173,130 | 73.9 | 42.85 | 9.43 |
| Whole, larger | 307,898 | 298,158 | 94.8 | 57.90 | 13.04 |
| In place | 255,538 | 204,290 | 63.1 | 50.50 | 11.39 |
| Pictures first | 255,538 | 204,290 | 63.4 | 47.60 | 10.65 |
| Exchanged | 254,857 | 203,609 | 67.1 | 49.59 | 11.18 |

The mixed form took fewer positions and less total collection time than the larger whole image. The compact whole image was cheaper in aggregate. The reader still missed 244 questions in the proposed condition. No efficiency multiplier for a general visual model follows from this comparison.
