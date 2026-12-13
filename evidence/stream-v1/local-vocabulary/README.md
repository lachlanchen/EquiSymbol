# Can a visual language model write an unencoded sign?

A drawing can occupy one position between words and come back in an answer before it has a name. The [direct writer](../../../radial/stream_assisted_words.py) learned when to switch between words and pictures. It scored 347 of 512 on a bilingual reading test. A model that had the same visual input and learned to type picture numbers scored 355. The paired difference was −1.56 percentage points (95% interval −5.00 to +1.81). **There is no established advantage for the direct output rule.** There is evidence that the system uses shape when it needs to match different examples of handwriting.

## What the model sees

Give a picture a temporary address in one request. Keep its entire RGBA rectangle. Project a small view through two frozen encoders, mix the features with a fixed orthogonal sign vector for that address, and insert it as a position in the sentence. The model can refer to a prior picture and its immediate neighbours in two of the attention blocks. The ordinary text alphabet stays intact. A gate splits the next decision between text and attention over the pictured positions. Occurrences of identical pictures contribute to one probability before picking an answer. A drawing selected in this way is fed back in its visual form. Its original pixels are copied. There is no attempt here to synthesize unseen calligraphy.

For the comparison, put an ordinary bracketed number beside each visual position and let a second adapter write these numbers in text. It gets both visual encoders too. Only a fully generated reference to a real position earns the picture. The experiments without pixels and without identity remove one input from the fitted direct model at inference. Neither is a retrained smaller model.

## Free answers

The [first panel](panel.json) contains 2,176 requests per condition. The table gives whole replies, requiring all the ordinary letters, ordered original pictures, and an end. The compact column uses the earlier [native writer](../interleaved/) on exactly these requests. The writing task replaces an answer or a character within it by a drawing in the original XQuAD context. It is a controlled change to a reading task. On the historical charts the task specifies a caption, so position and caption can suffice even with the strokes hidden.

| Task | Requests | Direct | Numbers | Hide strokes | Remove identity | Compact |
|---|---:|---:|---:|---:|---:|---:|
| Part of the answer changed | 512 | 347 | 355 | 354 | 146 | 218 |
| Whole answer changed | 512 | 480 | 484 | 481 | 278 | 405 |
| Two named stages, in order | 128 | 128 | 128 | 128 | 30 | 128 |
| Handwriting, same recording | 128 | 128 | 128 | 39 | 128 | 128 |
| Handwriting, different recording | 128 | 44 | 46 | 19 | 38 | 51 |

On partial changes the direct writer gains 25.20 points over the compact writer (20.83 to 29.51), with a much larger language backbone. Removing identity costs 201 of 512 successes on balance. Hiding strokes costs none on balance. This test gives little evidence that the shape itself determines what to write. The first two rows use 128 groups per language with two questions each. The paired interval for partial changes gives English and Chinese equal weight and resamples the 28 underlying article groups. See the [predeclared scoring rules](protocol.md), [all interventions](result.json) and [answer digests](freeze.json).

## Where the pixels matter

The first 128 handwritten queries covered only seven classes. On different recordings the direct minus hidden difference was +19.53 points (5.71 to 32.14). The [extension](extension.md) adds the other 852 queries and keeps the first 128 replies without regenerating them. It uses the original test's 980 tables, each with eight rows. These are repeated materials, with 49 classes as the paired sampling units.

| Different recordings | Correct / 980 | Direct minus this method, points (95% interval) |
|---|---:|---:|
| Direct | 365 | — |
| Hide strokes | 135 | +23.47 (18.67 to 28.27) |
| Remove identity | 342 | +2.35 (0.82 to 3.98) |
| Write numbers | 362 | +0.31 (−1.84 to 2.55) |
| Compact visual writer | 385 | −2.04 (−4.18 to 0.20) |
| Nearest shape with known key positions | 426 | −6.22 (−8.57 to −3.67) |

Changing the question changed 796 of the direct replies, versus zero when strokes were hidden. On 131 tables it got **both** questions right. On the identical recording it scored 980. A matching rule given the positions of the keys has an extra structural cue. Both it and the small writer are strong comparators. The complete [replay](complete/freeze.json) and [breakdown](complete/result.json) retain the negative result for the proposed improvement. The later [compact intervention](../handwriting/affinity/) has its own controls.

## Cost and reproducibility

[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) contributed 2,127,532,032 frozen parameters including 406,957,056 for vision. The separate handwriting encoder has 264,864. Each adapter saw 49,152 examples over 1,536 updates on one 4090 D. The [direct fit](direct.json) trained 2,232,321 parameters in 548.2 seconds with 9.10 GB peak allocation. The [numbers fit](handles.json) trained 1,837,056 in 577.7 seconds with 9.61 GB peak. Each duration is for fitting, excluding the shared [feature cache](observations.json), checks and assembly. All weights count at serving. Reusing a fixed code for local pictures does not remove the text table.

Generation including setup took [171.4 seconds](replies-direct.json) for the three direct conditions and [79.7 seconds](replies-handles.json) for the numbered condition. The additional 3,408 questions per condition took [89.7 seconds](complete/direct.json) and [58.2 seconds](complete/handles.json) respectively. These durations cover batched jobs. Interactive latency is a separate measurement. [Preflight](preflight.json), [visual arithmetic](vision-arithmetic.md), [training](training.md), [source inventory](roster.json) and [method](plan.md) document the checks and references. Source files, weights and raw answers stay local.

A separate [recount](../../../research/recount_stream_foreign.py) matched all 2,176 full-surface comparisons per condition and all 3,920 handwriting rows. It checked both answers and the change in returned pixels in each of the 7,840 method-by-table groups, including the 512 reused rows per method where a previous reply exists.
