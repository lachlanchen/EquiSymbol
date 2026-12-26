# A small update reads more printed questions

[Design](protocol.md) · [Mathematics](theory.md) · [Fitted weights](../../../models/glyph-stream/reading-gain/) · [Sealed responses](sealed.json) · [Results](result.json) · [Independent recount](recount.json)
[Local installation and commands](../../../models/glyph-stream/reading-gain/) · [All 100 example replies, including failures](gallery.md)

A learned change to **81,920 normalisation coefficients** improved the reader on 5,000 questions about photographs and on paired questions about passages. Its clearest limitation was also on passages. It answered both questions on 67 of 256 passages. That is 44 more than the unadapted reader, but 33 fewer than the larger Ink update.

All readers used the [same Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) and wrote through the same glyph interpreter. We changed the gains inside the last ten reading blocks. Each channel can become more sensitive while the others compensate. The change preserves the component along the old gain vector before rounding. The deployed file replaces 20 existing vectors. This requires **148 times fewer fitted coefficients** than the 12,124,160 in Ink. The 8,767,123,696 parameters in the original model still participate in inference.

## What the camera reads

For [TextVQA](https://arxiv.org/abs/1904.08920) the scene was always a photograph. The question was either a second image or a typed string. The answer was freely written, with up to 32 actions. Each received agreement credit against ten original answers, in tenths. A reply that ran out of room received zero. Earlier studies had used the same photographs and questions. This is a paired comparison on known material.

| Reader | Question in print | Question in type |
|---|---:|---:|
| Original | 75.12% | 83.40% |
| [State](../ink-transport/) | 76.39% | 84.01% |
| [Ink](../ink-prediction/) | 77.52% | 82.38% |
| Gain | **78.10%** | 83.54% |

Against Original on printed questions, Gain earned more credit on 333 questions and less on 142. Mean credit increased by 2.98 percentage points (95% paired interval 2.31 to 3.67). The difference from Ink was 0.57 points (−0.01 to 1.18). The latter interval includes zero. On typed questions the change from Original was 0.14 points (−0.34 to 0.60). Gain reached the limit 10 times in print and twice in type.

## Two questions, one source

The passage and book rows count sources with **both answers exactly right**. The exchange replaces the passage while keeping the questions. The exchange gave Gain zero complete pairs. Compared with Original, Gain gained 46 passages and lost two. Its advantage was 17.19 points (12.50 to 22.27). Against Ink it gained ten and lost 43, a difference of −12.89 points (−18.36 to −7.42).

| Pictured input | Original | State | Ink | Gain |
|---|---:|---:|---:|---:|
| English passages, 128 | 21 | 24 | 68 | 52 |
| Chinese passages, 128 | 2 | 2 | 32 | 15 |
| Books and entries, 64 | 25 | 27 | 45 | 29 |
| Chart validation questions, 24 | 8 | 13 | 15 | 13 |
| Chart test questions, 24 | 10 | 15 | 18 | 18 |
| Science validation questions, 24 | 21 | 21 | 20 | 21 |
| Science test questions, 24 | 23 | 23 | 22 | 23 |
| WMT22 English to Chinese, 178 | .3837 | .3856 | .3849 | .3776 |
| WMT22 Chinese to English, 251 | .5191 | .5222 | .4790 | .5245 |

Chart and science counts are exact answers. Translation scores are mean sentence character F scores on the fixed WMT22 subsets. Results for all eight dictionary sources, the news and review passages and four translation domains remain in the [full tables](result.json). All 3,271 presentations entered the evaluation. Six hit the generation cap. Intervals resample the 3,166 photographs or entire source families 10,000 times. They condition on one fit of each model. They do not cover other initialisations or unknown upstream exposure.

The [prespecified reading test](protocol.md) passed. The replacement test failed on two requirements. The lower limit against Ink on passage pairs was below −6 points. The English to Chinese lower limit against Original was −.0250 against an allowance of −.0200. Keep the readers separately available. No deployment policy was selected on these scores.

## Costs and limits of compression

Training used the same 32,768 requests, 589,192 answer positions, 2,048 updates and paired predictions as Ink. [Fitting](fit.json) ran for 1,597 seconds and used 439 kJ at the GPU board on one RTX 4090 D. The [shared preparation](../ink-prediction/prefix.json) of frozen activations and teacher states took a further 3,915 seconds and 1,108 kJ. The terminal update occupies 165,592 bytes. Peak allocated GPU memory was 16.35 GiB for the training process and 17.53 GiB during generation. None of these measurements includes pretraining the base.

Of the 81,920 entries, 80,647 changed in storage. The [operator audit](replay.json) measures how the new gains change the next projection, keeping its input fixed. For the 20 local changes the median lower bound on the fraction of squared error left by **any** rank-32 approximation was 80.63%, with a range of 29.14 to 88.15%. An update with few fitted numbers can affect many independent directions. A different network can achieve a similar answer by other means.

The [first attempt at measuring the local operators](first-replay.md) stopped on a reporting error. In a separate interruption during answer generation on 22 December, eight verified blocks containing 5,262 answers survived. That process ran for approximately 1,114 seconds and lacked a terminal energy reading. [Resumption](write.json) reused those eight blocks and finished in 1,881 seconds, with 503 kJ measured over the resumed GPU interval alone. Across the two runs, completed inference batches took 2,861 seconds. The time spent on a partial block is included in the first process time. All 13,271 responses were verified as glyph paths before reference scoring. The [second implementation](recount.json) checked 53,084 responses across four models with the same glyph decoder and text normaliser. The source texts, images and full answer archives remain private.
