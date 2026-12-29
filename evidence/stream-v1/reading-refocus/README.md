# Learning to locate an answer in changing print

On a second printing of the same 96 Chinese paragraphs, the adapted visual reader located both answers in **both** unruled versions on 24 pages in one run and 28 in the other. The starting reader managed 15. Training on shape labels alone gave the same totals. The evidence supports learning to read changing print. It does not establish an effect from predicting the representation of a clean line.

[Design](protocol.md) · [Implementation](../../../research/reading_refocus/) · [Position scores](result.json) · [Independent checks](review.json)

## What changed

Transfer made the [original interval decisions](../press-cmrc/). Its language layers and all 7,900 optical keys stayed fixed. We trained 529,005 parameters in the eye. The complete reader has 85,836,590 parameters under the [reported count](focus1.json). Half of each batch drew from 1,143,254 complete 24-mark runs of Chinese training passages. The other half used the original optical schedule. Six views, shifts, stretching, blurring, reduced resolution and missing vertical bands altered the original print. The CMRC development paragraphs supplied no new training labels.

A fixed reader saw a clean version of each training sequence. Focus predicted its average direction at each corresponding location in the language model's coordinates. Partner paired it with a different line. Labels used neither target for gradients. The [derivation](meaning.md) explains which ambiguities this signal cannot resolve. [Gradient checks](preflight.json) on the objective differed by less than $10^{-15}$ in double precision.

Each of two seeds gave all three methods the same 8,192 batches, 393,216 lines and 9,437,184 letter positions. The first Focus run took 78.35 seconds in the optimizer loop on one RTX 4090 D. The whole board used 21.4 kJ during the recorded phase. This includes work unrelated to model arithmetic. The [six fitted eyes](write.json) and the starting reader then answered 4,032 requests on the same device. The [pixel check](seal.json) preceded the score. The earlier CPU control had the same answer counts and selected rectangles on all three views. Some detected sites differed.

## What the pictures permit

Each cell gives individual questions correct out of 192, followed by pages with both answers at accepted addresses out of 96. The last column requires four right answers across the two altered prints. For Ink the test is accepted spelling. For the smaller models it is the actual interval of returned marks. Ink uses a different reading and writing task.

| Method | Regular grid | Proportional | Reduced JPEG | All four |
|---|---:|---:|---:|---:|
| Transfer | 135, 51 | 76, 21 | 75, 19 | 15 |
| Labels 1 | 132, 51 | 100, 29 | 106, 34 | 24 |
| Labels 2 | 134, 51 | 105, 31 | 105, 34 | 28 |
| Partner 1 | 135, 51 | 99, 28 | 106, 34 | 24 |
| Partner 2 | 134, 51 | 106, 31 | 107, 36 | 28 |
| Focus 1 | 134, 51 | 101, 30 | 104, 33 | 24 |
| Focus 2 | 134, 51 | 105, 31 | 106, 34 | 28 |
| Earlier Ink | — | 144, 55 | 140, 51 | 49 |

On serif pictures the first Focus eye found a centre for 1,639 of 1,670 first-answer mark occurrences, up from about 90% to 98%. The number of pages with all sites for both answers grew from 33 to 71. Only 30 received two correct replies. Better segmentation still leaves substantial errors in reading and answer selection.

Averaging the two seeds before resampling articles yielded an 11.46 percentage point gain over the starting reader on the four-answer test (95% interval 2.08 to 20.83). Focus minus Labels was zero with interval [0, 0]. Focus minus Partner was zero with interval −2.08 to 2.08. These intervals describe variation over articles with these two sets of weights fixed.

The designated first Focus model gained 17 and lost eight four-answer pages. Its interval began at zero. On the grid two old successes became failures and two failures became successes. The lower bound was −4.17 percentage points against a tolerance of three. We retain the existing default. Choosing the second seed after scoring would invalidate the decision.

The first Focus model took 6.095 and 4.650 seconds over 192 requests in proportional type and JPEG. The archived Ink totals were 259.555 and 245.227 seconds. Ratios of 42.6 and 52.7 fell below 100, with deficits of 25 and 18 two-answer pages. These are warm measurements on this shared workstation, including framing. The results concern repeated development articles, with two paired synthetic printings per article. They establish neither generalization to arbitrary photographs nor parity with a general writer.
