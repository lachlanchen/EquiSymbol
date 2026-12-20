# Answering two different questions about the same page

[Run the reader](../../../models/glyph-stream/follow-ink/) · [All 11 browser examples](examples/) · [The trained weights](../../../models/glyph-stream/follow-ink/reader.safetensors) · [Independent checks](verification.json)

A depot issues helmets and lamps. The number of lamps on Friday changes when two numbers on the page trade places. Both the paragraph and the question can be typed. The reader sees the paragraph as an image and writes its answer as glyphs.

| Question | [First page](examples/printed-0/page.png) | [Second page](examples/printed-1/page.png) |
|---|---|---|
| How many lamps did the depot issue on Friday? | [![Actual first answer](examples/printed-0/answer.png)](examples/printed-0.png) | [![Actual second answer](examples/printed-1/answer.png)](examples/printed-1.png) |

The [saved question](examples/question.eqg) and [token list](examples/tokens.json) produced the same answer as typing on the second page. [Two pictured Chinese questions](examples/travel-0-0.png) returned 武汉 and 苏州, then 苏州 and 武汉 after the names changed places. We also [asked about the reader's own translation](examples/again.png). It answered 七点. All eleven demonstrations and their [original outputs](browser.json) are public. The examples were chosen in advance to check the interface. They do not estimate accuracy.

## What changed when each question was sent alone?

Each [MLQA](https://github.com/facebookresearch/MLQA) article supplied a page, two questions with disjoint answer addresses, and a second, unrelated page. The questions were pictures. A strict page success requires **both** answers correct on the original and **neither** correct on the unrelated page. Exact scoring needs the first annotated answer after NFKC normalization and edge trimming, with a natural stop by 64 decisions. All images in the article study are typeset. They include small changes of angle. The pages alone do not establish performance on handwriting or photographed books.

| Language and reader | Exact answers | Contains answer in a complete reply | Both correct | Strict page successes | Reached limit |
|---|---:|---:|---:|---:|---:|
| English, unmodified | 0/256 | 98/256 | 0/128 | 0/128 | 130 |
| English, Write | 155/256 | 177/256 | 49/128 | **46/128** | 0 |
| Chinese, unmodified | 0/164 | 10/164 | 0/82 | 0/82 | 138 |
| Chinese, Write | 59/164 | 105/164 | 12/82 | **12/82** | 1 |

Averaged equally across the two languages, the improvement on strict page success was **25.29 percentage points** (95% paired article bootstrap interval 19.94 to 31.07). This [single-request replay](individual-result.json) followed the [decision made in batches](result.json) on the same articles. [Independent reconstruction](verification.json) recovered all 2,520 responses and five interval comparisons. Typing instead of picturing the question produced 153/256 English and 62/164 Chinese matches. In English, 143 answers were correct both ways, 12 only from pictures and 10 only from typing. In Chinese these counts were 52, 7 and 10.

Many baseline responses were explanations or ran to the limit. In the earlier **typed** comparison an extra short-answer instruction alone brought the original model to 27/128 English and 5/82 Chinese articles with both answers correct. Write obtained 49 and 10 without that instruction. The difference averaged 11.64 points (6.86 to 16.86). A [separate comparison](../asked-to-copy/protocol.md) uses matched instructions on images. These are exact, format-sensitive scores. MLQA may be familiar to the pretrained model. The [selection and overlap screens](method.md) limit inference to eligible pages.

## Predicting the right place helped localization

Both models learn rank-eight updates in the last ten language blocks. Before the last three blocks, they can return to the original visual states. Write learns by next-piece likelihood. Follow also predicts the visual representation of each next piece and the distribution over its source positions. The [predictive objective](method.md) is supervised by locations. It borrows the idea of predicting a representation from [I-JEPA](https://arxiv.org/abs/2301.08243). It does not reproduce I-JEPA pretraining.

| Batched measurement | English | Chinese | Spanish | German |
|---|---:|---:|---:|---:|
| Write, strict page successes | 47/128 | 10/82 | 5/64 | 5/64 |
| Follow, strict page successes | 44/128 | 10/82 | 5/64 | 4/64 |
| Write, first attention peak touches first piece | 3/256 | 2/164 | 1/128 | 2/128 |
| Follow, same check | **176/256** | **80/164** | **56/128** | **51/128** |

Follow gave more mass to each question's own first region than to its partner's on [121/128 English and 72/82 Chinese pairs](sight.json). That change in attention did not improve the primary answer score. Follow minus Write averaged −1.17 points (−4.39 to 2.00). Silencing the extra route gave intervals spanning zero for both models on the original paired questions. The released reader is Write. **Its overlay is an unreliable guide to the answer's location.** Never treat a highlighted cell as a citation. [The visual quotation experiment](../visual-quote/protocol.md) tests a separate way to return original ink.

## Resources and reproduction

Two presentations of two questions on each of 3,472 training paragraphs from [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) and [CMRC 2018](https://github.com/ymcui/cmrc2018) gave 13,888 inputs. An RTX 4090 D and one CPU core produced a [shared prefix](prefix.json) in 868 seconds after [365 seconds of input preparation](projection.json). The [frozen-prefix check](trial.json) found bfloat16 logit differences on replay. Tested decisions agreed. Each model took 1,736 updates. [Write](write.json) trained for 716 seconds, [Follow](follow.json) for 714. Peak allocation during fitting was 8.40 GB. The reader adds 2,605,056 parameters to a 2,127,532,032-parameter Qwen3-VL-2B-Instruct backbone and a 4,044,182-parameter camera.

In [1,260 requests per model](individual.json), including exchanged pages and typed questions, the original reader took 1,103.36 seconds from input handling through answer collection, Write 402.47. The loops took 71,468 and 9,269 decisions respectively. Whole-board energy in those intervals was 192.64 and 61.64 kJ. This includes 632 scans per condition, with repeated views reused. The base restore took another 5.63 seconds. Median generation times after input preparation were 769 and 149 ms. Finishing sooner explains much of the difference. We cannot infer a faster operation at equal output length.

See the [protocol](protocol.md), [equations and screens](method.md), [visual path diagnostic](sight.md), [application check](service.md), [formal result](reading-bound.md) and [code](../../../research/follow_ink/). The data source resolver accepts an `EQUISYMBOL_PASSAGES` directory with the three [original files](../../../research/follow_ink/sources.py). The delivered weights allow inference without those corpora.
