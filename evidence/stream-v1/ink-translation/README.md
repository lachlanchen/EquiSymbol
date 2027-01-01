# Writing Chinese glyphs from a photographed English sentence

[Study design](protocol.md) · [Training](training.md) · [How the outputs were judged](evaluation.md) · [Scores](score.json) · [Recount](audit.json) · [Desktop and mobile tests](browser.json)

The reader can quote a name already printed on the page. Translating a whole message means choosing new marks and keeping the relationships between them. Both new writers learned to form Chinese replies from the image. Neither reached the prespecified mean character score of 0.25. **Keep quotations as the default.** A fluently written reply can omit a day or change a number.

## Inspect the model's own marks

In the [first typed example](examples/sample-0.png) the writer preserves the Sunday closing time and the request to return books. In the [two meetings example](examples/desktop-writer.png), the proposed reading includes Friday. The Chinese reply mentions the museum but loses Friday. This omission is downstream of the camera. Both examples are authored illustrations, outside the benchmark.

[Sunday reply](examples/sample-0.eqr) · [Two meetings input](examples/desktop-source.eqr) · [Chinese reply](examples/desktop-translation.eqr) · [Same input on the phone viewport](examples/phone-writer.png) · [Quoted answer](examples/desktop-quote.png)

Open an EQR file in the [page reader](../../../docs/read.md). Each file carries both an original ink stream and the proposed glyphs. A readback of the writer's output is possible without the writer's weights. The original and proposed marks of a scanned page can differ.

## How a translation is made

A visual trie divides the proposed English ink into runs. Its unigram scores and the initial six-layer encoder and decoder come from [Helsinki OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/tree/408d9bc410a388e1d9aef112a2daba955b945255). We replaced the source lookup and target vocabulary. A tied row for each output glyph acts as the previous input and as a choice when writing the next mark. The decoder paints one image at a time and reads its address back from the pixels before continuing. A separate action stops the reply. Unrecognized English shapes remain in the original stream. The output alphabet is finite.

Each model received three passes over 1,356,752 real English–Chinese pairs from News Commentary, TED2020 and OPUS-100. We updated all 64,772,192 parameters. The original system has 77,484,009. The 16.4% reduction concerns the bilingual network alone. It excludes the shared camera, its question reader and the application. In each arm, one pass per example had local optical damage. In the second arm we also predicted a representation of the clean region from its damaged view. A frozen encoder provided this target.

| One RTX 4090 D | Writing alone | With prediction |
|---|---:|---:|
| Updates | 19,257 | 19,257 |
| Target actions | 123,790,710 | 123,790,710 |
| Training loop, seconds | 777.8 | 813.1 |
| Board energy over measured interval, kJ | 233.0 | 243.6 |
| Correct next actions on 41,174 supplied histories | 29,382 | 29,388 |
| Changed suffixes after one replaced bitmap, out of 32 | 30 | 32 |

The bitmap intervention replaces the first emitted mark with a different mark before feedback. The very next action changed on 29 and 30 of 32 calibration sources. The [physical audit](verification.json) checked 23,926 cells and 718 returned streams. [Eight checked results](kernel.json) cover parts of the mathematics. These checks establish a causal input to the next step. The translations still require a fidelity test.

## Held-out translation

Of 998 [WMT24++ segments](https://huggingface.co/datasets/google/wmt24pp), 329 from 68 documents met the [input and overlap rules](reservation.json) and the document cap. Five matching training or calibration targets were excluded. Earlier exposure through the inherited model is unknown. The camera read 319 printed inputs exactly, with 11 edits in 31,299 characters. A separate [screenshot study](photos.json) located usable text on 43 of 170 documents. An external recognizer located English regions for evaluation. Only their original pixels entered the reader. The camera got 23 of these 43 complete readings right, with 101 edits in 3,924 characters. The two panels may share material. This is a test of selected regions, without automatic page navigation.

| Mean sentence chrF2 | Writing | With prediction | Original |
|---|---:|---:|---:|
| Typeset, 329 | 0.1997 | 0.2008 | 0.2072 |
| Same sources supplied as typed glyphs | 0.2013 | 0.2011 | 0.2088 |
| Screenshot, 43 | 0.1894 | 0.1877 | 0.1628 |
| Same sources supplied as typed glyphs | 0.1988 | 0.1977 | 0.1867 |
| Nonempty stops on typeset input | 328 | 327 | 328 |
| Preserved digit sequences on 57 eligible typeset inputs | 36 | 33 | 48 |

The original comparator translates the same proposed reading with the original vocabulary. All three use greedy generation. Every screenshot reply stopped. On typeset inputs the writing-only model gained 0.1833 [0.1668, 0.2013] relative to switching documents. The predictive treatment gained 0.0010 [−0.0064, 0.0085] over writing alone. The lower endpoint is below zero. On screenshots the writing-only model's gain over the original was 0.0267 [−0.0064, 0.0604]. Intervals are paired 95% percentiles over 10,000 whole-document resamples. Averaging precision and recall before computing F2 left both decisions unchanged. A second calculation checked 4,464 scores and 60 intervals.

## Meaning

A single bilingual model acting as investigator read 135 distinct cards from 48 documents with system identities masked and no reference translations. Identical answers within an item share a judgment. These descriptive grades depend on one reader with unknown prior exposure. They have no independent human confirmation. Here each triple gives complete, partial and missed meanings in that order.

| Source | Writing | With prediction | Original |
|---|---:|---:|---:|
| 32 typeset | 4 / 24 / 4 | 5 / 23 / 4 | 9 / 18 / 5 |
| 16 localized screenshots | 4 / 11 / 1 | 4 / 10 / 2 | 3 / 10 / 3 |

The score shortfall persists on clean typed inputs. The errors include names, numbers and informal expressions. Improving the camera alone leaves these failures in the bilingual model. The application exercised the writing-only model on a desktop and an emulated phone. Eight held readings in the application reproduced the recorded replies. Training material, assessment wording, model weights and benchmark pages remain local. [Training code](../../../research/ink_translation/train.py) · [Writer](../../../equisymbol/ink_translation/pen.py) · [Proof source](../../../research/formal/InkTranslation.lean)
