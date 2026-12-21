# Word choice and the edges of a quotation

[Design](protocol.md) · [Learning](method.md) · [Proof](theory.md) · [Answers](result.json) · [Paired recount](recount.json) · [Public examples](examples/)

The 24-layer multilingual reader located **308 of 512** short answers on the first printing and **300 of 512** on the second. The earlier 12-layer reader, Deep, located 279 and 271. The increase was 5.66 percentage points in both printings. The 95% intervals were [1.37, 9.96] and [1.76, 9.77] points. Each comparison reuses the same 128 English comments and 128 Chinese stories, with two different questions per page. A change of font does not give another 256 independent observations.

The larger reader costs about twice as much warm time as Deep. It also changed the language prior. The two systems we trained on this prior differ in one probability rule and **neither rule won consistently**. We keep the earlier default.

## What are the letters?

![First illustrated notice](examples/notice/page.png)

![First illustrated question](examples/notice/question.png)

| Original marks selected from the page | Separate proposed spelling |
| --- | --- |
| ![Original pixels of Room 207](examples/notice/0-answer.png) | ![Output letters spelling Room 2O7](examples/notice/0-spelling.png) |
| [Glyph packet](examples/notice/0-answer.eqg) | [Glyph packet](examples/notice/0-spelling.eqg) |

The reader found the correct room and confused zero with the letter O in its transcription. On all four previously published demonstration notices it located all eight supported answers in each of six input conditions. It spelled eight correctly from typed text, native token IDs or glyph packets and seven from the photographed variants. These are [authored checks](product.json). When asked to name the lecturer it returned [binary stars](examples/notice/2-answer.png). A system required to choose an interval also quoted something on all four questions lacking an answer.

## Where is the evidence?

We used the earlier [printed questions and article screen](../evidence-geometry/population.md). A run is a contiguous sequence of marks identified by the optical dictionary. The image reader selects a pair of runs and cuts one quotation of at most 96 marks. The frozen [deepset multilingual reader](https://huggingface.co/deepset/xlm-roberta-large-squad2/tree/dafe59921a75cdffc06ed3ad6e45c581b22b85cc) supplies contextual states and endpoint scores. We took the published XLM-R weights under CC BY 4.0, gathered 32,768 visual addresses and used the 12th, 18th and 24th layers. A new branch learns the relevance of pairs and the precision of their edges. There is no text answer list at evaluation. Earlier exposure through the inherited language weights remains possible.

For each printing, Locations and Spellings count individual questions out of 512. Pair counts pages on which **both** questions located the right marks, out of 256. Erased counts individual locations after hiding the question. Spelling requires the complete reference after removing whitespace. The separate Qwen3-VL-2B-Instruct control returned text and has no location measure.

| System | Locations | Pair | Spellings | Erased |
| --- | ---: | ---: | ---: | ---: |
| Conserve | 308 / 300 | 100 / 94 | 285 / 298 | 46 / 47 |
| Flat | 298 / 301 | 94 / 93 | 277 / 298 | 29 / 33 |
| Frozen language prior | 265 / 265 | 79 / 80 | 243 / 265 | 10 / 10 |
| Deep | 279 / 271 | 88 / 78 | 260 / 270 | 52 / 49 |
| Bound | 244 / 242 | 72 / 68 | 229 / 241 | 36 / 40 |
| Qwen 2B | — | — | 98 / 111 | — |

| Corpus | Questions | Conserve | Flat | Deep | Pairs with both locations, Conserve / Deep by printing |
| --- | ---: | ---: | ---: | ---: | ---: |
| English comments | 256 | 189 / 183 | 180 / 182 | 181 / 172 | 73 / 67 and 68 / 56 |
| Chinese stories | 256 | 119 / 117 | 118 / 119 | 98 / 99 | 27 / 21 and 26 / 22 |
| English encyclopaedia | 74 | 58 / 59 | 59 / 58 | 57 / 57 | 22 / 24 and 25 / 22 |
| German stories | 128 | 39 / 42 | 40 / 44 | 23 / 27 | 6 / 1 and 9 / 1 |

The last two rows are separate exploratory comparisons. The headings of 37 encyclopaedia pages were too few for the original three-corpus comparison. On Chinese stories in the first printing, the new model gained 41 answers and lost 20 relative to Deep. On German stories a larger proportion of individual answers improved, but only nine of 64 pages gave two correct locations even on the better printing. The study used [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and [M2QA](https://github.com/UKPLab/m2qa). This is a reused panel of short printed passages. We did not evaluate free explanations.

## Does preserving probability help?

Let $p_i$ be the probability of two boundary runs and $q_{ij}$ a positive weight for an allowed cut inside them. Conserve assigns $p_i q_{ij}/\sum_k q_{ik}$. Flat normalises over all cuts together. The [projection identity](theory.md) guarantees the intended run mass for Conserve. Its effect on answers is empirical.

We evaluated both laws on both completed networks. Applying Flat to weights trained with Conserve reduced location counts from 308 to 274 and 300 to 279. Applying Conserve to weights trained with Flat reduced them from 298 to 279 and 301 to 275. Both networks learned to use their training normaliser. Comparing the two trained systems directly gave differences of +1.95 [−0.59, 4.49] and −0.20 [−2.54, 2.15] points. These do not meet the two-print criterion.

Conserve surpassed the frozen prior in location accuracy by 8.40 [4.88, 11.72] and 6.84 [3.32, 10.35] points. Against Deep, both-answer accuracy improved by 4.69 [−1.18, 10.94] and 6.25 [0.39, 12.11] points. The first interval includes zero. The English lower limit for individual locations in the first printing was −3.125 points, below the −3 point margin. We resampled whole articles within collection 10,000 times for paired 95% percentile intervals. The [independent computation](recount.json) reproduced all 870 intervals.

## Resources and replay

Each trained system has 349,502,784 parameters including the camera and writing components. The frozen language pathway has 336,395,266 and each trained refinement has 6,827,078. Deep has 31,165,916 in total. Both fits shared the frozen forward pass at every update. Each made 10,796 updates on 335,002 questions including 45,842 pairs. The successful [training traversal](fit.json) took 832.2 seconds on one RTX 4090 D. Peak allocated device memory was 8.31 GB. The physical board counter advanced 249.8 kJ over the recorded interval, excluding host energy and including any other board use.

The first 826.2-second traversal failed the fresh reload comparison before evaluation. After a [training-only diagnosis](diagnosis.json) we [repeated both complete fits](repeat.md) from the initial weights and used deterministic scoring. The first scoring program incorrectly assumed that the original 448 reservations were equal in number to the 357 printed pages. We checked all 448 addresses and used the original 357 accepted IDs in order. The 11 exposure matches and 80 surplus reservations were already outside the [fixed print list](../evidence-geometry/population.md). All [17,136 outputs](emit.json) were [closed](seal.json) before that correction and remain unchanged.

Across 192 timed calls per printing, Conserve took 1.677 and 1.734 seconds, Deep 0.852 and 0.917 seconds, and the earlier Qwen measurement 66.662 and 75.477 seconds. Warm single-question times include the image and the return of the quotation. The Qwen and Bound clocks come from separate runs on the same hardware with the same pages. The ratios against Qwen were 39.74 [29.90, 50.35] and 43.53 [34.84, 52.78]. Neither qualifies for a hundredfold claim.

On the research workstation with the original camera, local training and language assets, use the [command](../../../equisymbol/read_interval.py) below. The earlier [camera release](../visual-phrases/protocol.md) keeps its weights private. The public pictures and output packets require no access to the training materials.

```sh
python -m equisymbol.read_interval --fit-sha256 2977d20a1dd12786cec13b0d5f93abf59d09a3e4bacb1b447b70fc5dabfeef36 \
  --image evidence/stream-v1/interval-fibres/examples/notice/page.png \
  --question-image evidence/stream-v1/interval-fibres/examples/notice/question.png \
  --out /tmp/read-room
```
