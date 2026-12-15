# When the same eye draws and reads

The tied writer has **537,019** learned parameters, below one hundredth of the 54,752,710 parameters in the [larger visual writer](../) alone. It missed the quality requirement. The separate writer has 561,595 parameters. Its extra 24,576 weights remove the sharing constraint. Neither replaces the larger model. These counts cover the segmented-image route through the small writer and its character readout. They exclude preparation of the pictures, a font, any reference library and the independent frozen classifier used in training and in a second reading.

## What the transpose preserves

Let a motor state produce $X(u)=f(A^T u+b)$ where $f$ rounds monotone shade values and the first visual layer is $R(x)=Ax$. If the two drawings differ, then

$$
(u-v)^T[R(X(u))-R(X(v))]>0.
$$

Each changed pixel contributes positively. Thus the **linear** reading of a drawn image identifies it on the range of this pen in exact arithmetic, even though the visual layer has only 96 coordinates for 256 shades. [Derivation and limitations](reciprocity.md) · [Formal statements](../../../../../research/formal/StreamCursive.lean)

In 256,983 generated occurrences, 255,704 distinct drawings had distinct linear readings in both float32 and bfloat16. After the local nonlinear network, bfloat16 merged eight pairs. On the first 16 training requests all 80 measured drawings survived a separate float64 calculation. The worst transpose identity error was $2.85\times10^{-14}$ or less. See [tied readings](tied/generation/separation.json) and the [separate control](separate/generation/separation.json). The result concerns distinctions between drawings. Which drawing to emit and whether to stop remain learned decisions.

## What the models actually answered

Each run used two RTX 4090 D cards and 165,707 optimizer steps on the same five-stage schedule. Each saw 34,164,584 request presentations, 8,656,392,405 input cells and 2,004,016,578 prediction actions. These counts include repetitions. Tied and separate training took 7,832 and 7,817 seconds respectively. The [one and two GPU checks](probes.md) were discarded before those fits. The paired [training](tied/fit.json) and [control](separate/fit.json) receipts bind the final weights. Their [independent](tied/fit-audit.json) [audits](separate/fit-audit.json) verify the training schedule.

| Outcome | Denominator | Larger | Shared | Separate |
|---|---:|---:|---:|---:|
| MLQA English | 512 | 305 | 66 | 68 |
| MLQA Chinese | 512 | 81 | 13 | 8 |
| XQuAD English | 1,190 | 744 | 197 | 201 |
| XQuAD Chinese | 1,190 | 334 | 43 | 53 |
| English questions choosing both unnamed drawings in both arrangements | 52 | 21 | 1 | 1 |
| Illustrated page, right two pictures in order | 1,024 | 941 | 61 | 144 |
| Illustrated page, complete answer | 1,024 | 572 | 21 | 40 |
| Short arithmetic, English | 640 | 272 | 0 | 0 |
| Short arithmetic, Chinese | 640 | 49 | 0 | 0 |

The [tied](tied/generation/freeze.json) and [separate](separate/generation/freeze.json) runs each returned 15,280 responses before scoring. They used the same requests as the larger writer. These panels include familiar material. In the illustrated experiment an article was supplied. A complete response requires the correct name, pronunciation, ordered drawings and stop. A second reading through the fixed classifier gave the same total complete counts. Even the shared pen had 997 pronunciations correct. It produced just two pictures on 292 questions, and got the ordered pair right on 61. The separate pen produced two pictures on 621 questions. The 95% paired interval on complete answers for shared minus separate was [−3.42, −0.39] percentage points. All four corresponding intervals for MLQA and XQuAD included zero.

On the 256 translations the shared writer stopped once, the separate writer fourteen times and the larger writer twice. The earlier assistant stopped 255 times. Compare their chrF scores and every other control in the [complete comparison](result.json). Keep the earlier assistant for translation. [Comparison rules](design.md) · [Tied reading](tied/generation/interpretation.json) · [Separate reading](separate/generation/interpretation.json)

## Parameter savings and response time

These [CPU](cpu.json) and [GPU](cuda.json) timings include the deployed eye and spelling readout. The full route uses 104.51 times as many learned scalars as the shared route. Float32 parameter storage was 224,484,716 and 2,148,076 bytes respectively. The larger on-disk checkpoints also store other tensors. See the files and tensor counts in each timing receipt.

| Device | Model | Parameters | Reply (ms) | One action (ms) | Actions | Returned cells | Exact replays |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Larger | 56,121,179 | 841.49 | 707.91 | 564 | 2,871 | 28 |
| CPU | Shared | 537,019 | 37.64 | 16.02 | 543 | 790 | 33 |
| CPU | Separate | 561,595 | 45.07 | 16.33 | 638 | 2,251 | 33 |
| RTX 4090 D | Larger | 56,121,179 | 66.34 | 24.47 | 564 | 2,871 | 29 |
| RTX 4090 D | Shared | 537,019 | 35.44 | 8.29 | 543 | 790 | 34 |
| RTX 4090 D | Separate | 561,595 | 51.99 | 9.56 | 642 | 2,255 | 33 |

Each pass used the same 34 segmented questions at batch one. Timings are the median of five rotating measured passes divided by 34, after a warm-up. Reply time includes a complete write and reading the result, excluding packaging. One action measures a new read of the source and the first output decision alone. The last three columns count events over the 34 questions. A replay requires all action signatures, the original output cells and the stop to match the corresponding saved generation. A different batch shape or device can change a visible shade. On the GPU one separate-writer trajectory also changed its actions. All five sweeps repeated the output, interpretation and stop of their own warm-up.

The shared writer was 22.36 times faster for a complete response on one CPU core and 1.87 times faster on the GPU. It returned only 790 cells against 2,871. For one action the ratios were 44.19 and 2.95. The small models did not meet the quality criteria, so the measured speed and parameter savings cannot be interpreted as savings at matched quality.
