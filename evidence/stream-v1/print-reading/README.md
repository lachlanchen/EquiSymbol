# When should a reader look at the whole image?

[From a wrong number to the right result](reuse.md) · [Make a glyph stream from a photo](camera.md) · [Study design](protocol.md) · [Selection](selection.json) · [All comparisons](result.json) · [Answer format](format.json)

We printed 768 questions twice. A small model chose how to show each image to the same writer. It chose the proposed glyphs alone for 933 of 1,024 arithmetic pictures. It used the picture together with the proposed glyphs for 433 of 512 science pictures. **The writer gave the required answer on both prints for 438 questions.** It did so for 247 when it saw the image alone.

## Reading and deciding

The camera keeps the image, estimates the positions and order of the marks and proposes a spelling. An unlabelled packet of glyphs can convey this proposal or preserve the actual cuts. The marks used as language input here are the reader's **proposed spelling**. A crop and an interpretation can be different. The original cuts remain available even when the spelling is wrong.

We trained a [selector](fit.json) on 576 other questions, two prints per question. It predicts the benefit of each presentation from print geometry, the eye's confidence and statistics of its reading. Each decision precedes writing. The selector has no task label, reference spelling or candidate answer. Its 1,747 stored numbers take 17,334 bytes in the [published file](../../../models/glyph-stream/print-choice/selector.npz). This excludes the 4,044,182 optical weights and the much larger writer. We used the same local prediction update on Qwen3-VL-2B-Instruct throughout. A [separate comparison](../print-transfer/) tests the downloadable writer.

The [three sets](method.md) contain 256 questions each from the test portions of GSM8K, Ape210K and ARC Easy. Each question has an ordinary print and a second rendering with a different typeface, tilt, lighting and compression. The arithmetic task asks for working and the number alone on the last line. We score that line. For science, the complete answer must be the correct label. An incomplete answer fails. The typed control receives the original wording once.

| Required answer on both prints | Photo | Marks | Together | Choice | Typed | Choice gains / losses vs photo |
|---|---:|---:|---:|---:|---:|---:|
| English arithmetic | 31 | 99 | 27 | 94 | 136 | 76 / 13 |
| Chinese arithmetic | 14 | 131 | 14 | 122 | 140 | 108 / 0 |
| Science | 202 | 62 | 231 | 222 | 66 | 26 / 6 |
| All 768 | 247 | 292 | 272 | 438 | 342 | 210 / 19 |

With the three sets equally weighted, Choice gained 24.9 percentage points over Photo (95% paired interval 21.6 to 28.1), 19.0 over Marks (16.7 to 21.2) and 21.6 over Together (18.4 to 24.7). Resampling used whole questions and kept the two pictures together. The comparison uses the choice recorded [before any test answer](decision.json) to select among the [frozen runs](freeze-held.json). Three image presentations and the typed control involved 11,308 generated replies across new and repeated questions. Choice reused the selected arm. We have no evidence that it improves on an operator who already knows the collection. Picking each collection's best training view gave 461. The ceiling from choosing separately for every test picture with its outcome in hand was 499.

We screened earlier experiments and training text. In Chinese arithmetic 27 stems matched previous patterns after replacing numbers. Among the other 229, Choice passed 107 against 14 for Photo. Public pretraining exposure is uncertain. All new images are controlled renderings. A naturally photographed page, an unfamiliar writing system and a handwritten problem need separate checks.

## What changes when format matters less?

The same [stored replies](format.json) can be checked for just the final number anywhere in the reply or a correct initial science label. We still require completion. This secondary count uses the looser rules on both prints of each question. A correct number alone does not establish a correct explanation.

| Relaxed check on both prints | Photo | Marks | Together | Choice | Typed | Choice gains / losses vs photo |
|---|---:|---:|---:|---:|---:|---:|
| English arithmetic | 128 | 181 | 166 | 172 | 188 | 60 / 16 |
| Chinese arithmetic | 109 | 187 | 131 | 180 | 192 | 77 / 6 |
| Science | 223 | 237 | 231 | 227 | 238 | 8 / 4 |
| All 768 | 460 | 605 | 528 | 579 | 618 | 145 / 26 |

The arithmetic advantage survived. Choice gained 17.2 points over Photo in English (10.9 to 23.4) and 27.7 in Chinese (21.5 to 34.0). The science gap fell to 1.6 points (−1.2 to 4.3). Across all three sets the highest relaxed score from a picture came from reading the marks alone.

The [independent wording check](wording.json) helps explain the change. On 163 science pictures the proposed glyphs recovered even the whitespace, giving the same model input as typing. Only 41 elicited the correct label alone through Marks, compared with 156 for Together. Adding the photo also changes the instruction. The observation cannot separate the effects of wording and layout. For nine of 185 matching prompts across both languages at least one recorded field of the two replies differed between the two batches.

## What does the selector keep?

| Repeated photographs | Images | Photo | Marks | Together | Choice | Typed |
|---|---:|---:|---:|---:|---:|---:|
| ARC Challenge | 1,170 | 835 | 387 | 946 | 930 | 406 |
| MGSM | 250 | 21 | 138 | 25 | 106 | 137 |
| IFEval | 63 | 20 | 31 | 25 | 26 | 31 |

These [earlier questions](../visual-retention/) have one image each. All three passed the prior retention requirement. The results justify offering a choice for printed questions. The photo remains the default.

## Work per answer

| Batched run | Pictures | Input positions | Writing decisions | Seconds |
|---|---:|---:|---:|---:|
| [Photo](answers/held/photo.json) | 3,019 | 851,286 | 114,694 | 653.3 |
| [Marks](answers/held/marks.json) | 3,019 | 229,036 | 172,107 | 696.1 |
| [Together](answers/held/together.json) | 3,019 | 1,068,246 | 107,026 | 686.6 |

One RTX 4090 D. Counts omit padding. The runs started from prepared photographs and readings. We spent another [880.7 seconds](camera-held.json) on the separate one-core camera and its record checks. Cutting the prompt by 73% with Marks did not pay back a 50% rise in writing steps. Total time for one request also includes the camera and depends on the actual reply.

## Check the comparison

[Source code](../../../research/print_reading/) · [Independent recount](../../../research/print_reading/wording.py) · [Format analysis](../../../research/print_reading/format_shift.py) · [Paired success identity](../../../research/formal/PrintChoice.lean) · [Proof checks](proof.json)

On English arithmetic, 109 ordinary and 114 altered images passed with Choice. Success changed between prints on 35 questions. Subtracting 35 from 109 + 114 and dividing by two gives 94 double successes. A better average on single pictures can still conceal a loss on pairs. The proof gives the exact condition and a counterexample. Input text and individual benchmark replies stay local.
