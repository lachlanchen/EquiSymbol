# Asking two questions about one picture

[Study design](protocol.md) · [Reader](../../../equisymbol/page_inquiries.py) · [Prefix cache](../../../research/page_inquiries/generator.py) · [Evaluation](result.json) · [Repeat and stop analysis](stops.json)

Reading two questions in sequence took 4.77 and 4.88 ms per page at the median. Keeping one optical direction per detected mark reduced the time for an entire pass by 25.8% and 36.5% against a reader that opened each picture twice. Against the previous open-page interface the savings were only 11.1% and 10.0%, below the required 20%. One repeated confidence changed. The original service remains the reference.

## What a later question can reuse

The camera compares each visual direction with the whole optical alphabet once. A later question needs the scores of its own signs and the original normalizer. It can reconstruct these probabilities by inner products. No answer, spelling or evidence selected for an earlier question enters the next. Each incoming question still receives its own six-layer contextual reading. For Qwen3-VL-2B-Instruct we kept the causal cache of the common image prefix, removed the suffix that belonged to the first question and supplied the next suffix. We checked the prompt tensors against two independent readings. The models saw the second question only after finishing the first.

The data are the [previously evaluated pages](../evidence-geometry/). We retained 128 English Reddit comments, 128 Chinese stories, 37 English Wikipedia articles and 64 German articles. Each received two prints and two questions per print. The first two collections form the bilingual comparison. Wikipedia fell below the planned minimum. German was an additional language probe. No new examples or independent generalization test enter this measurement.

## Answer quality

All three implementations of the visual reader matched the previous locations, original and proposed ink, spelling and missing signs on all 1,428 calls per method. The first Qwen answer matched in 714 of 714 sessions, the second in 681 of 714. The new Qwen scores use the actual answers and stops. The reader selects up to 96 marks in the input. An unrestricted generator can answer other kinds of questions that this procedure cannot address.

| Print | Question | Exact sites | Exact spelling | Qwen independent | Qwen prefix |
|---|---|---:|---:|---:|---:|
| Sans | First | 126 | 119 | 53 | 53 |
| Sans | Second | 118 | 110 | 45 | 47 |
| Serif | First | 131 | 130 | 60 | 60 |
| Serif | Second | 111 | 111 | 51 | 50 |

Each row has 256 questions. Against prefix reuse the lower limits of the paired spelling advantage were 13.7 and 14.5 percentage points on English comments, 22.7 and 22.7 points on Chinese stories. Both original input controls passed. The aggregate also obscures limitations. The visual reader spelled only 81 and 80 of 256 answers to the Chinese stories, and 8 and 12 of 128 on the German pages.

## Clocks and stopping

One RTX 4090 D, one CPU core, no swap and a separate process for each method. Each timed pass used the first 16 pages of each primary collection. The first response includes opening the compressed picture. Three passes followed warmup. First, second and session times are separate medians across the individual requests or sessions. The final column is the median of the three pass totals.

| Print | Page path | First, ms | Second, ms | Session, ms | p95, ms | 32 sessions, s |
|---|---|---:|---:|---:|---:|---:|
| Sans | Read twice | 3.418 | 3.105 | 6.494 | 8.129 | 0.20999 |
| Sans | Open page | 3.997 | 1.466 | 5.504 | 6.812 | 0.17534 |
| Sans | Retain directions | 3.493 | 1.233 | 4.767 | 5.865 | 0.15591 |
| Sans | Qwen prefix | 140.750 | 127.222 | 291.934 | 1966.316 | 19.42567 |
| Serif | Read twice | 3.801 | 3.463 | 7.263 | 9.823 | 0.24357 |
| Serif | Open page | 3.954 | 1.465 | 5.420 | 6.607 | 0.17180 |
| Serif | Retain directions | 3.679 | 1.202 | 4.881 | 5.968 | 0.15457 |
| Serif | Qwen prefix | 202.050 | 162.376 | 426.540 | 1970.217 | 23.67217 |

The full pass ratios relative to Qwen prefix reuse were **124.59 and 153.15**. At the median session the ratios were 61.24 and 87.38. The median first responses differed by 40.29 and 54.92 times. For the second alone the factors rose to 103.22 and 135.11.

The [post hoc stopping check](../../../research/page_inquiries/stops.py) found 8 of 32 sans and 9 of 32 serif sessions in which a Qwen answer reached the cap. Restricting both systems to the same sessions where the generator ended both answers naturally gave pass factors of **62.88 and 80.05** and median session factors of 47.34 and 55.89. This restriction selects on one model's behavior. The main comparison keeps every call.

Repeated calls included all four sources. Full numerical agreement was 378/384 for the [serial reader](serial.json), 383/384 for the [open page](open.json), 383/384 for the [retained direction](retained.json) and 384/384 for the [generator](generator.json). Every reader difference affected only the reported probability, by at most 0.000000328. The results therefore meet the quality and full-pass ratio thresholds but fail the full repeatability and open-page saving criteria. We cannot claim a general hundredfold acceleration.

## Memory and energy

The reader has 20,519,132 learned entries including 3,145,728 discrete assignments. The generator has 2,127,532,032 parameters. No new parameters enter page reuse. At the median across all 714 sessions the open reader retained 1,135,881 device bytes per page, the new reader 307,008. Each padded site uses 533 bytes. The generator's prefix needed 45,989,888 logical bytes with 53,444,608 allocated to the cache at the median. These sizes cover different state. The reader also retained the original intensities, coordinates and observations on the host with separate medians of 427,200, 8,784 and 4,392 bytes. Shared buffers and model storage are additional. Across the whole process peak allocated device memory was 343,167,488 bytes with retained directions and 4,430,269,440 bytes for Qwen.

Across **all four collections** the three timed sweeps cost 645, 559, 531 and 47,455 J on the board in table order. These 384 sessions per method have a different source mix from the primary clocks. The readings include other activity on the board, exclude CPU electricity and do not measure training energy.
