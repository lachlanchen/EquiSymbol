# How much does the model need to change before it writes?

[Questions and hypotheses](protocol.md) · [Measured comparisons](result.json) · [Independent recount](recount.json) · [Both demonstrations](demo.json)

The two small updates both helped on real photographs with a pictured question. State also improved agreement with the question in type. Its improvement held in the paired resampling of these photographs. **Neither update recovered the benefit of adapting ten layers while reading.** The extra geometry in Odds had a measurable cost. It lost to State on printed questions by 0.41 points (95% paired interval 0.17 to 0.66).

## From the classroom to a photograph

We predicted the teacher's final state when reading type from the state the student reached when reading print. The 32,768 training records included reference books, roots and affixes, historical character drawings, printed passages, bilingual translation, conversation and scientific or chart questions. We gave each record the same weight, including its stop. State used squared distance. Odds used disagreement in the log odds of drawing one beginning or another. Both replaced a learned correction in ten blocks by a rank-14 affine correction just before the writer chose a visible path and boundary.

Each small update has **118,784 fitted numbers** (475,352 bytes with file metadata) against 12,124,160 for Ink, a factor of **102.07**. Each still needs the full 8,767,123,696-parameter Qwen3-VL reader. The 102-fold saving concerns the update alone.

| Reader | Printed | Typed | Print at full credit | Type at full credit | Passage pairs | Book pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 75.12 | 83.40 | 3317 | 3747 | 23 | 25 |
| Answer | 77.38 | 82.17 | 3444 | 3692 | 102 | 45 |
| Shuffle | 77.42 | 82.38 | 3444 | 3713 | 101 | 45 |
| Ink | 77.52 | 82.38 | 3448 | 3707 | 100 | 45 |
| State | 76.39 | 84.01 | 3375 | 3780 | 26 | 27 |
| Odds | 75.98 | 83.76 | 3348 | 3768 | 27 | 30 |

The first four columns use the same [5,000 questions](https://textvqa.org/) posed by people about 3,166 photographs. The first two are mean credit in per cent against ten references. Full credit counts complete answers with a score of one. The final columns count two correct answers about the same passage or book entry out of 256 or 64 pairs. Every reader saw the same test presentations. The four larger or unchanged readers are from the [earlier study](../ink-prediction/). We reused its 53,084 responses and checked them again alongside 26,542 new ones. Earlier results were known. We cannot rule out exposure during pretraining.

| Printed comparison | Gained | Lost | Unchanged | Change in points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| State minus Original | 128 | 53 | 4819 | 1.27 | 0.86 to 1.71 |
| Odds minus Original | 113 | 59 | 4828 | 0.87 | 0.47 to 1.28 |
| State minus Ink | 221 | 289 | 4490 | −1.13 | −1.83 to −0.42 |
| Odds minus Ink | 217 | 315 | 4468 | −1.54 | −2.26 to −0.82 |
| Odds minus State | 19 | 42 | 4939 | −0.41 | −0.66 to −0.17 |

Gains count improvements of any size, including partial credit. The intervals resample whole photographs 10,000 times. State also gained 0.61 points over Original in type (0.28 to 0.95). Ink lost 1.02 in that comparison. State and Odds both missed **one** of the eight original conditions. Neither established a loss of less than one point against Ink on pictured questions. The apparent closeness on photographs also conceals 74 fewer complete passage pairs for State. All six readers solved zero complete pairs on exchanged passages.

| Reader | English to Chinese | Chinese to English | Charts | Science |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.3837 | 0.5191 | 10 | 23 |
| Answer | 0.3722 | 0.4763 | 18 | 22 |
| Shuffle | 0.3834 | 0.4847 | 18 | 23 |
| Ink | 0.3849 | 0.4790 | 18 | 22 |
| State | 0.3856 | 0.5222 | 15 | 23 |
| Odds | 0.3903 | 0.5215 | 13 | 23 |

Translation is mean character F score on the original 178 and 251 WMT22 sentences respectively with photographed requests. Neither small update shows a clear translation change from Original in either direction. All four paired intervals include zero. Charts and science each contain 24 questions. These are small retention samples.

The [issued streams](sealed.json) include 105,974 decisions for Odds and 105,301 for State. The two readers reached their length limits on 51 and 47 presentations respectively, including 16 and 14 pictured photo questions. All limits, empty replies and other stop types remain in the record.

## Two questions you can inspect

**“左侧的两个绿色英文标题中，位置偏下的是哪个单词？”** The [original plant diagram](../survey-reader/sources/plant.png) by LadyofHats has two green labels at left. State returned the lower one. Original and Odds named the upper one. This is the only improvement for State over Original in the sixteen diagram requests with pictured questions.

| Original | State | Odds |
| --- | --- | --- |
| ![Original prints Chloroplast](examples/original/chart/14/pictured/answer.png) | ![State prints Vacuole](examples/state/chart/14/pictured/answer.png) | ![Odds prints Chloroplast](examples/odds/chart/14/pictured/answer.png) |

All three answered **4** when asked about the number of minima of the blue curve on [a second diagram](../survey-reader/sources/sine.png), instead of two. The authors' pictured requests gave 14, 15 and 14 exact completed matches out of 16. All three got 15 with typed questions. See [the drawing credits](../survey-reader/) and [all diagram answers](demo.json).

**“Translate to Chinese. The last ferry leaves before sunset.”** All three wrote the same reply. [Read the original output stream](examples/state/ordinary/03/pictured/answer.eqg).

![The answer reads 最后一班渡轮在日落前离开。](examples/state/ordinary/03/pictured/answer.png)

Some open responses illustrate clear failures. All three ran into the 96-decision cap on [the first pictured time calculation](examples/state/ordinary/01/pictured/answer.png). The spelling explanation for [happy to happiness](examples/state/ordinary/05/pictured/answer.png) attributes the change to a vowel change, omitting the change of final y to i after a consonant. Neither a saved stream nor a new image led any of the three readers to copy its first completed pictured reply exactly. All six copy trials used their own answer to the fare question. These are illustrations, with no independent meaning grades.

The [clean installation](desk.json) used 291 files (27,427,861 bytes) plus the backbone and runtime dependencies. The 151 calls, including a final check after removing the updates, took 232.0 seconds with startup and 39.96 kJ on the board. The repeat matched the original.

## Cost on one RTX 4090 D

The [shared pass](../ink-prediction/prefix.json) through the teacher and the visual prefix took 3,915.4 seconds, with 1.108 MJ registered by the board meter. Reusing those activations, we completed the final ten frozen layers, counted all 589,192 actions including stops, collected the common cross-products in double precision and assembled the metric. Including model setup, this took another [863.0 seconds](statistics.json), with 0.202 MJ at the board. Solving both regressions on one CPU core, writing and checking the factors took [48.6 seconds](fit.json). For comparison, the earlier [Ink fit](../ink-prediction/fit-ink.json) after the shared pass took 1,656.0 seconds with 0.452 MJ.

The complete 13,271 responses took [3,053.1 seconds with Odds](write-odds.json) and [3,028.5 seconds with State](write-state.json), with 0.846 and 0.842 MJ at the board. Peak allocated and reserved memory were 18.83 and 23.70 GB in each run. Times include startup and saving. Board readings exclude host energy. The measurements cover batched inference. Interactive requests are timed separately.

The first numerical check compared different matrix operation shapes. It stopped before the evaluation. In the corrected [replay](replay.md), changing the batching changed some bfloat16 values, with unchanged decisions at all 384 checked positions for each map. The deployed correction and its removal matched the reference with like shapes.

## Ask a question

Use the [shared reader installation](../shared-reader/). With a sparse checkout include the tracked files listed in [transport-files.txt](../../../transport-files.txt) before restoring the reader. The examples below require one 24 GB CUDA GPU and the original [backbone](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). They run on the device and use an empty directory for each reply.

```sh
python -m equisymbol.read_transport --map odds --sight \
  --text 'I leave at 09:42 and the trip takes 57 minutes. When do I arrive? Use HH:MM.' \
  --limit 96 --out trip
python -m equisymbol.read_transport --map state --sight \
  --photo --phrase --page sign.png --text 'Where is the exit?' --limit 32 --out exit
```

Remove `--sight` to send the same question as type. The model first draws its answer in the system's glyph representation. Inspect `answer.png` or supply the stream `answer.eqg` as a page. The [16 diagram and 8 open requests](desk.md) include ordinary conversation without a separate source photograph. They illustrate behaviour. They were written by the authors and are excluded from the transfer and retention estimates.

[Interpreter](../../../equisymbol/read_transport.py) · [Controlled replays](replay.md) · [Method and linear algebra](theory.md) · [Kernel output](proof.json)
