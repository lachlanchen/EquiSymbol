# What survives between the camera and the writer?

The camera mattered more than changing the writer on these Chinese pages. With the same page writer, Pressure raised exact replies with the right location from 16 to 109 out of 512. With Pressure held fixed, the earlier reader reached 104. Replacing it improved character overlap substantially but left the change in exact retrieval uncertain.

[Plan](protocol.md) · [Camera and source binding](capture.json) · [Answer production](answers.json) · [Physical replay](reopen.json) · [Paired scores](result.json) · [Recount](check.json)

## A controlled change at the stream boundary

The [earlier experiment](../ink-pressure/) taught a camera called Pressure to accommodate variation in strokes, scale and spacing. A short reader followed that camera. We took the same optical network and its character frames, preserved the two planes of each mark, and handed the visual reading to the [page writer](../answer-runs/). It uses the language layers of Qwen3-4B-Instruct-2507 with the learned bilingual reading update. It can quote a continuous run or decline. The combined reader uses neither an additional fit nor a reference lookup. It opens the [wider table](../full-script/) only if the smaller one cannot name every mark.

The [128 published development passages](https://github.com/MatNLP/CMedMRC/tree/6f7b2f30516f566f60d102e190485fa267b69041) were selected in the [original study](../ink-pressure/protocol.md). We tested two questions on each, printing the passage and questions in each of two typefaces. These are repeated views. The earlier reader could carry information between the two calls. The page writer receives each question independently. The comparison measures the entire answering procedure. The ordinary camera control keeps the new writer fixed. The displacement control gives the same question to the next Pressure passage cyclically.

| Path | Calls | Replies | First | Second | Exact | Located | Both | Both located | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pressure and earlier answer reader | 512 | 512 | 65 | 39 | 104 | 104 | 11 | 11 | 0.4214 |
| Ordinary camera and page writer | 512 | 363 | 10 | 9 | 19 | 16 | 0 | 0 | 0.3928 |
| Pressure and page writer | 512 | 455 | 53 | 56 | 109 | 109 | 18 | 18 | 0.7104 |
| Different Pressure page | 512 | 0 | 0 | 0 | 0 | — | 0 | — | 0.0000 |
| Typed and page writer | 256 | 246 | 39 | 37 | 76 | — | 10 | — | 0.8039 |
| Typed and earlier answer reader | 256 | 256 | 63 | 46 | 109 | — | 21 | — | 0.5905 |

First and Second count exact replies to each question in turn. Both requires two exact responses on the same page view. Located requires an exact answer and at least 0.8 intersection over union of nonspace mark centres with a matching occurrence at the [actual cited location](../ink-pressure/positions.md). The comparison with a different page retains the original answer key. That page cannot supply a location. Each typed input is tested once. For exact wording we remove whitespace. F1 counts overlapping characters with multiplicities, using the best available reference. No retry, refusal, partial answer or length failure receives exact credit.

### Separate printings

| Path | Face | Calls | Replies | First | Second | Exact | Located | Both | Both located | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pressure and earlier answer reader | kuaile | 256 | 256 | 13 | 9 | 22 | 22 | 1 | 1 | 0.2857 |
| Pressure and earlier answer reader | smiley | 256 | 256 | 52 | 30 | 82 | 82 | 10 | 10 | 0.5570 |
| Ordinary camera and page writer | kuaile | 256 | 171 | 2 | 1 | 3 | 2 | 0 | 0 | 0.3192 |
| Ordinary camera and page writer | smiley | 256 | 192 | 8 | 8 | 16 | 14 | 0 | 0 | 0.4664 |
| Pressure and page writer | kuaile | 256 | 207 | 14 | 22 | 36 | 36 | 4 | 4 | 0.6112 |
| Pressure and page writer | smiley | 256 | 248 | 39 | 34 | 73 | 73 | 14 | 14 | 0.8095 |

### Paired differences

The page writer gained 60 exact replies and lost 55 relative to the earlier Pressure reader. The five extra successes were unevenly distributed. KuaiLe rose from 22 to 36, while Smiley fell from 82 to 73. On typed material the earlier reader won by 33 answers. We therefore retain the existing default and offer Pressure as an explicit camera for pictures.

| Contrast | Measure | Gains | Losses | Difference, points | 95% interval |
|---|---|---:|---:|---:|---:|
| Ordinary camera and page writer minus typed and page writer | Exact | 3 | 136 | −25.98 | −31.25 to −20.90 |
| Pressure and page writer minus different Pressure page | Exact | 109 | 0 | 21.29 | 16.80 to 25.98 |
| Pressure and page writer minus Pressure and earlier answer reader | Exact | 60 | 55 | 0.98 | −3.91 to 6.05 |
| Pressure and page writer minus Pressure and earlier answer reader | Located | 60 | 55 | 0.98 | −3.91 to 6.05 |
| Pressure and page writer minus ordinary camera and page writer | Exact | 98 | 8 | 17.58 | 13.09 to 22.27 |
| Pressure and page writer minus ordinary camera and page writer | Located | 100 | 7 | 18.16 | 13.67 to 23.05 |
| Pressure and page writer minus typed and page writer | Exact | 33 | 76 | −8.40 | −12.90 to −3.91 |
| Typed and page writer minus typed and earlier answer reader | Exact | 34 | 67 | −12.89 | −19.53 to −5.86 |

Average the two questions and both printings within a passage before resampling 128 whole passages, with replacement, 10,000 times using PCG64 seed 30270510. Counts against typed input compare each print with the same typed answer. Intervals are two-sided percentiles. The [complete record](result.json) includes answer coverage and F1. The independent calculation checked 2,560 answer records and 20 paired intervals.

## What crossed the boundary

Every observed Pressure mark and location agreed with its earlier recording. Both the passage and question travel as paired visual packets. The writer receives the proposed marks. It returns a sequence of written marks and the selected interval on the input. The interval supplies the original crops for inspection. We checked the source pixels, independently reconstructed every written decision and reopened every produced answer packet.

| Camera | Fields | Missing | Mark positions | Field seconds |
|---|---:|---:|---:|---:|
| typed | 384 | 0 | 93,483 | 25.63 |
| rows | 768 | 0 | 192,570 | 539.17 |
| strokes | 768 | 0 | 183,721 | 300.41 |

The 1,792 new calls included 654 using the smaller alphabet and 1,138 using the wider one. Every request could be processed. We checked 26,372 returned marks against their cited reading positions. Reading the input fields took 873.0 s for the full capture process. The answer process took 709.5 s including 36.6 s to restore, with 9.59 GiB peak allocated and 0.0332 kWh measured on one RTX 4090 D. The timings include validation and file handling. Board energy excludes CPU power.

The private capture, generation and replay area used 198,127,616 bytes on disk. The page writer declined all 512 displaced questions. On intact pictures it still declined 55 questions, ran out of room twice and returned 346 completed quotations that did not match an accepted answer. A complete quotation may still omit essential words or include too much of the surrounding text.

The questions concern medicine. This test measures quotation from supplied text. It gives no evidence of safe clinical reasoning. The paper and public repository include aggregate results only. Passages, questions, answer keys, returned text and pictures stay private. Pretraining exposure is unknown.
