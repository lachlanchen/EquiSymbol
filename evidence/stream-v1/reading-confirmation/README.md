# Reading the same document in two typefaces

[Design](protocol.md) · [Exclusions](exposure.json) · [Deployed weights](selection.json) · [Outputs](freeze.json) · [Generator](generator.json) · [Scoring correction](scoring.md) · [All outcomes](result.json)

Across 512 questions on unfamiliar documents, a visual reader with 21.16 million learned parameters returned **118 and 135** exact spellings in two typefaces. Qwen3-VL-2B-Instruct returned **134 and 126**. The reader was 98.37 and 108.25 times as fast over complete passes. Median individual requests were 47.63 and 52.32 times as fast. Neither the speed criterion in both faces nor the quality criterion across collections passed.

## What the reader saw

Each of 256 documents had two questions with disjoint accepted intervals. Sources came from [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and [M2QA](https://github.com/UKPLab/m2qa). After excluding earlier documents and overlapping training material, we checked 288 passages for matching 47-character runs against 9,258,002 pretraining records. One English and two Chinese news passages matched. We kept the first 64 eligible documents per collection in the recorded order. We cannot exclude paraphrases or establish exposure for the outside generator.

The same paragraphs were printed twice. Fonts and line breaks changed. Both entries received a whole PNG and a typed question. The visual readers convert the question into glyphs, find their own boundaries in the image and select a span of at most 96 marks. The output contains original ink, visual spelling and location. Qwen independently generates text with a fixed instruction and must stop for credit. It supplies no answer boxes. Printed answers ignore whitespace. The reader receives no Qwen output in training or inference for this comparison.

## Exact answers

The four collection columns give spellings out of 128 each. Location requires the correct marks in the source image. Both columns at right count documents with both questions right, out of 256. Every correct reader spelling also had the right location. All replies are counted, including the generator's 36 and 32 length limits.

| Print | Model | English news | English reviews | Chinese news | Chinese reviews | Spelling | Location | Both spellings | Both locations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sans | Installed | 32 | 18 | 11 | 10 | 71 | 130 | 4 | 23 |
| sans | Interaction | 54 | 27 | 21 | 16 | 118 | 129 | 19 | 27 |
| sans | Qwen | 70 | 37 | 17 | 10 | 134 | — | 29 | — |
| serif | Installed | 45 | 34 | 12 | 9 | 100 | 127 | 10 | 17 |
| serif | Interaction | 69 | 32 | 19 | 15 | 135 | 138 | 24 | 25 |
| serif | Qwen | 65 | 34 | 17 | 10 | 126 | — | 26 | — |

The change from the installed model includes the camera, language training and implementation. It added 47 and 35 correct spellings (9.18 and 6.84 percentage points, paired 95% intervals 5.66 to 12.89 and 3.52 to 10.16). The gain in **both locations** was less clear at 1.56 points (−1.95 to 5.08) and 3.13 (0.39 to 5.86). Individual location accuracy fell by more than three points in at least one collection per face. Keep the installed model available.

Erasing the question reduced correct locations from 129 to 42 and from 138 to 44. Removing the image reduced the generator to 4/512. The controls test different input dependencies. In the first typeface, the reader trailed the generator on English news by 12.50 spelling points (−21.88 to −2.34). In the second, the lowest collection lower limit was −11.72 points. Neither cleared the required −3 points. Intervals resample documents 10,000 times within collection, preserving both questions, models and renderings together. Collection weights are equal.

## Cost of a first answer on one RTX 4090 D

Three warm passes covered both questions on the first 16 documents per collection. Each request starts from bytes and pays again for page conversion. The timed subset is smaller than the quality set. Time per correct spelling divides the total time of all three passes by the number of exact replies in those passes. All 2,304 repeat calls matched the original output.

| Print | Model | Median pass, 128 questions (s) | Median question (ms) | 95th percentile (ms) | Time per correct spelling (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| sans | Installed | 4.772 | 37.46 | 58.74 | 251.43 |
| sans | Interaction | 0.430 | 3.38 | 4.23 | 17.39 |
| sans | Qwen | 42.336 | 161.13 | 1074.12 | 1234.94 |
| serif | Installed | 5.256 | 38.49 | 70.76 | 158.22 |
| serif | Interaction | 0.432 | 3.37 | 4.28 | 11.69 |
| serif | Qwen | 46.802 | 176.39 | 1123.30 | 1201.41 |

The speeds differ because some generated answers take much longer than the median. There are 2,127,532,032 learned parameters in the generator, 100.56 times the reader count. The reader includes its writer, even though this job only selects and spells. Its 84.63 MB of weights are accompanied by buffers, a reuse table (73.50 MB), bitmaps (116.88 MB) and 37.70 MB of working structures. These quantities measure different parts of the system and need not be disjoint. The generator has 4.26 GB of weights and 11.51 MB of configuration and preprocessing files. Reader and generator loads were 4.53 and 1.40 s, with peak device allocations of 314 MB and 4.42 GB. Separate complete inference stages took 199 s for both visual systems and 708 s for the generator. These timings describe extractive reading on rendered paragraphs. They do not measure the cost or quality of a conversation, translation or unconstrained visual generation.

The main remaining error is that many answers point to the wrong part of the document. The [next training study](../question-change/protocol.md) transfers the changes induced by asking two questions on one passage. These documents cannot serve as a new independent test of a later change.
