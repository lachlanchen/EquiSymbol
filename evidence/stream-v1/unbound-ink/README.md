# When the right answer is absent

[Experiment](protocol.md) · [Probability model and Lean results](theory.md) · [Earlier boundary comparison](../interval-fibres/) · [Compact reader](../visual-calibration/) · [Measurements](grade.json) · [Independent calculation](recount.json)

The shuttle leaves from the north gate at the [museum](../interval-fibres/examples/travel/page.png). The last trip is at five in the afternoon. The printed notice gives no fare. These are the three original answer strips in response to those questions.

![Shuttle notice](../interval-fibres/examples/travel/page.png)

| Question | Issued glyphs | Transcription |
| --- | --- | --- |
| 开往海洋博物馆的班车从哪里出发？ | ![North gate](../interval-fibres/examples/travel/0-answer.png) | 北门 |
| 最后一班车什么时候发车？ | ![Five o'clock in the afternoon](../interval-fibres/examples/travel/1-answer.png) | 下午五点 |
| 班车的票价是多少？ | ![Weekend](../interval-fibres/examples/travel/2-answer.png) | 周未 |

The proposed fare illustrates two errors. The source says 周末, meaning weekend. The reader selects it as an answer to the wrong question and mistakes 末 for 未 when naming the marks. The predicted glyphs preserve the source strokes. The same rule declined the [lecturer question](../visual-calibration/) on all six input routes. On all four authored pages the model kept eight of eight correct locations and refused three of four unsupported questions in each presentation. The [72 checks](decisions.json) use previously shown pages. The output digests above match the earlier unconstrained reader's files.

## The cost of asking for stronger evidence

The [349,502,784-parameter system](scale.json) includes a transferred multilingual language model and trained visual boundaries. It restored the same 2,856 earlier decisions. To decide whether to issue a quotation we estimate the total evidence for answer locations at the coarse scale, retain the competing empty alternative and redistribute the occupied mass within the detailed image. We divide the selected interval's mass by the mass on the empty alternative. This is **Transport**. In the [derivation](theory.md) a single occupied state corresponds to one location in a finite partition function. The account makes no assumption that a biological reader actually performs this calculation.

The calibrated intervention failed its criteria. In particular, rejecting answers confidently on English pages did not carry over to Chinese. The score below averages exact location on answerable questions and refusal on absent ones. The numerator in the second column is the number of originally correct locations still visible after the decision.

| Population | Kept / correct | Refused / unsupported | Score | Change from compact, points [95% interval] | Change from Peak [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQuAD clean | 2,399 / 3,208 | 3,917 / 4,180 | 76.41% | +11.14 [9.27, 12.99] | −0.10 [−0.21, 0.00] |
| SQuAD JPEG | 2,441 / 3,238 | 3,926 / 4,180 | 77.04% | +9.97 [8.18, 11.73] | −0.10 [−0.20, 0.00] |
| DuReader clean | 104 / 113 | 269 / 587 | 34.22% | −13.02 [−15.79, −10.28] | −2.85 [−4.02, −1.69] |
| DuReader JPEG | 104 / 113 | 268 / 587 | 34.13% | −13.02 [−15.78, −10.27] | −3.04 [−4.16, −1.96] |
| M2QA Chinese | 1,072 / 1,108 | 230 / 1,784 | 26.48% | −8.52 [−10.11, −6.93] | −2.40 [−3.07, −1.77] |

The respective numbers of supported questions were 4,058, 460 and 2,676. Both questions were answered correctly on 2,007 and 2,046 of 3,644 English pairs, zero of three DuReader pairs on each print and 91 of 1,784 M2QA pairs. The additional answerable checks retained 244/389 and 250/389 correct English locations and 233/244 and 221/237 Chinese ones. Ten thousand paired draws sampled articles for the first two collections and passages within domains for M2QA. These development observations have been reused. The pretrained encoder has seen SQuAD training data, with other exposures incompletely known. There were 35 English article clusters. Under the [prior screen](../quote-or-silence/) no English questions remain. On 748 unmatched M2QA questions Transport located 158 and refused 26 correctly, versus 122 and 137 with the compact model.

Peak uses the strongest unrefined location. Concentration uses the final conditional location probability alone. The Transport differences from Concentration on clean print were +9.02 [7.34, 10.69] in English, +8.92 [6.21, 11.70] on DuReader and −11.50 [−12.96, −10.06] on M2QA, in percentage points. Learning which page contains the answer and locating the marks on that page present distinct challenges.

### Dependence on calibration

The score uses the [same group assignment](../visual-calibration/) and 658 calibration examples. Among previously correct locations, the tenth lowest of 135 scores in the first group and second lowest of 34 in the other set the thresholds. For Transport these two log ratios are **6.35** and **−5.50**. The zero threshold issues an answer whenever its weight exceeds or equals absence. The following controls were fixed before the evaluation. All cells give the balanced location score in percent on clean images.

| Method | SQuAD | DuReader | M2QA |
| --- | ---: | ---: | ---: |
| Transport, calibrated | 76.41 | 34.22 | 26.48 |
| Transport, zero | 78.47 | 48.63 | 39.70 |
| Peak, zero | 78.44 | 49.81 | 41.48 |
| One count per coarse location, zero | 78.48 | 47.80 | 36.65 |
| Repeat each weight for every legal cut, zero | 77.97 | 47.97 | 38.10 |
| Selected interval's own coarse location, zero | 78.40 | 52.20 | 46.38 |

The large changes under a fixed zero threshold show that calibration uncertainty matters. No control replaced the primary rule after scoring.

## Speed on the same questions

The clock covered one page and one typed question at a time through production of a reply on an RTX 4090 D. [Transport ran later](emit.json) than the [compact reader and Qwen3-VL-8B-Instruct](../visual-calibration/). The paired requests were identical. These figures compare the restored systems and exclude process start, weight load, warm-up and evidence filing. The score here uses spelling after removing whitespace in place of location. Per language the 128 passages each supply one supported and one unsupported question.

| Population | Transport hits / refusals | Transport / compact / 8B seconds | 8B to Transport time ratio [95%] | Transport minus 8B, points [95%] |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 72 / 118 | 3.034 / 2.177 / 244.614 | 80.62 [76.89, 84.64] | +22.27 [15.23, 29.30] |
| M2QA | 46 / 14 | 2.840 / 2.010 / 257.751 | 90.77 [85.33, 96.77] | −5.86 [−11.33, 0.00] |

Neither speed interval reaches 100. The system used 793,588,992 parameter bytes, 194,441,862 auxiliary bytes and a measured peak of 1,068,142,080 allocated GPU bytes. Loading took 4.81 s and warm-up took 3.11 s. The [verification](seal.json) covered all 25,078 question and print combinations and the timed replay. A second reduction checked 376,170 decision records and 1,071 interval calculations, with zero numerical discrepancy.

## Ask the reader

Use a research installation with the original [visual and language weights](../interval-fibres/), visual calibration and a new output directory. The [program](../../../equisymbol/read_unbound.py) accepts text, token IDs, images and glyph streams. Neither original protected pages nor research model weights are redistributed.

```sh
python -m equisymbol.read_unbound \
  --scale-sha256 93077a6dddb836efaed51d05684cfcbc4f8e9099cdcd5ca0ab2067c718a32dab \
  --image evidence/stream-v1/interval-fibres/examples/travel/page.png \
  --question-text '最后一班车什么时候发车？' --out last-shuttle
```

The reader runs separately from the main desk. The more accurate English score came at the price of losing supported quotations, and the direction of the result reversed on both Chinese collections.
