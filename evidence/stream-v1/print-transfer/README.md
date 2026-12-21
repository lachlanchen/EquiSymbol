# A choice of view can reverse its effect with another reader

[Study design](protocol.md) · [Reader settings](answers.json) · [Primary results](result.json) · [Second scoring rule](recount.md) · [Independent computation](recount.json) · [Try the reader](../../../READING.md)

Giving a visual reader a proposed spelling helped it include the right number. It often added notation or extra words when asked for that number alone. With the original language weights, a camera trained to choose a view for another writer reduced success on both prints from **66 to 38 of 384** questions. Its score under a more permissive rule rose from 233 to 300. Photo remains the default.

## Two views of each question

Within each collection, use ranks 17 to 144 of the [earlier comparison](../print-reading/). Each question appears on its own, once in an ordinary print and once with a second font and simulated changes of lighting, tilt and compression. These questions are held out from fitting the selector but were in the earlier evaluation. Exposure during pretraining is unknown.

Photo supplies the complete picture. Choice uses the fixed optical reader and 1,747 learned selector coefficients to decide whether to supply the picture, the proposed reading or both. The original cuts survive in the returned object. The proposed reading is a transcription. The reader has no access to its reference answer at inference.

Use `--model page --replay`, with a single photographed question and no attached source page. The installed system loads the page update and bypasses it when there is no separate page. Each turn ran twice, with `--print-mode photo` and `--print-mode choice` in alternating order. Both calls processed the question image. The 51 repeated Photo requests gave identical decisions, positions, visible replies and stops.

| Correct on both prints, required format | Photo | Choice | Gained | Lost | Change (percentage points, 95% paired interval) |
|---|---:|---:|---:|---:|---:|
| [GSM8K](https://arxiv.org/abs/2110.14168) | 40 | 4 | 2 | 38 | −28.1 [−36.7, −19.5] |
| [Ape210K](https://arxiv.org/abs/2009.11506) | 26 | 16 | 8 | 18 | −7.8 [−15.6, 0.0] |
| [ARC Easy](https://arxiv.org/abs/1803.05457) | 0 | 18 | 18 | 0 | +14.1 [+8.6, +20.3] |

Require a correct number alone on the final line, or just the science label. An unfinished answer always fails. Neither arithmetic interval has a positive lower bound. The gain on science does not earn a general recommendation. Intervals use 10,000 resamples of whole questions within a collection.

| Correct on both prints, relaxed | Photo | Choice | Gained | Lost | Change (percentage points, 95% paired interval) |
|---|---:|---:|---:|---:|---:|
| GSM8K | 76 | 96 | 24 | 4 | +15.6 [+7.8, +23.4] |
| Ape210K | 48 | 86 | 44 | 6 | +29.7 [+20.3, +39.1] |
| ARC Easy | 109 | 118 | 10 | 1 | +7.0 [+2.3, +12.5] |

Accept the last number anywhere, or a correct label at the start followed by a non-alphanumeric boundary or the end. The number might occur in the calculation. The label may be followed by a long explanation. This score does not verify an argument or adherence to the instruction.

## What transferred?

In the earlier batched run with a trained prediction update, the same selector took English arithmetic from 15 to 44 of these 128, Chinese from 9 to 61 and science from 104 to 112. Of the 36 English questions gained, none remained gains on the installed reader. Sixteen became losses. Seven of the 52 Chinese gains recurred. These experiments changed batching, execution and the language model update together. They cannot separate those effects. The earlier run obtained each choice by selecting from frozen alternative replies. The new one made every choice before producing that reply.

## What it cost

| Mode on 768 photographs | Input positions | Output steps | Reached limit | Cumulative seconds |
|---|---:|---:|---:|---:|
| Photo | 199,069 | 100,346 | 200 | 972.0 |
| Choice | 142,434 | 72,433 | 74 | 768.8 |

One CPU core and one RTX 4090 D processed the 1,536 responses. These times include the optical reader and writing through export to memory. Generation with the archive checks took 1,891.5 s after loading. Peak allocated GPU memory was 4.102 GiB. The 2,134,183,017 parameters include the 2,127,532,032 pretrained backbone weights, 4,044,182 optical parameters, 2,605,056 page weights and the selector. No further optimization took place. The shorter total does not imply a speedup at equal accuracy.

[Generation](../../../research/print_transfer/read.py) saved both streams of visible glyphs and decisions. [Evaluation](../../../research/print_transfer/score.py) checks the original images, order and the complete archived packets before joining references. A [separate scorer](../../../research/print_transfer/recount.py) recomputes both checks and the paired comparisons against the earlier writer. The public records identify the private responses, source material and output archives by digest.
