# Can a reader follow the answer when its letter changes?

Only **93 of 20,676** questions kept the same winning option under
every cyclic order of the choices for the 79.52M assistant. Only **49**
of these stable choices were right. MiniMind 3 retained 37, with 17 right.
Both systems usually preferred letters other than A. In the original
order A won just 792 and 189 times, respectively.

With the output alphabet fixed in advance, we ranked the joint probability
of each permitted letter followed immediately by the stop symbol. Each
rotation moved the text to a new letter. Averaging the log probabilities
of the *same text* across rotations cancels an additive bias for a letter
or a fixed option position. It leaves interactions between content and
position intact. The [registration](plan.md) followed the original
[free-answer test](../). This is a separate multiple-choice diagnostic
on the same material.

## Correct choices with a fixed answer alphabet

Entries for each model give the original order, one shift and all orders
combined. The final column gives the paired difference in percentage
points between models under the combined score, with marginal 95%
intervals over the original question or source clusters.

| Collection | N | Chance | Assistant | MiniMind 3 | Assistant − MiniMind 3 |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 25.0% | 303 / 284 / 294 | 290 / 294 / 296 | −0.17 [−3.76, 3.41] |
| ARC-Easy | 2,376 | 25.0% | 648 / 594 / 685 | 586 / 604 / 588 | 4.08 [1.43, 6.69] |
| HellaSwag | 10,042 | 25.0% | 2,637 / 2,511 / 2,762 | 2,570 / 2,446 / 2,467 | 2.94 [1.72, 4.14] |
| BoolQ | 3,270 | 50.0% | 2,012 / 1,246 / 1,889 | 2,017 / 1,251 / 1,893 | −0.12 [−1.88, 1.62] |
| C3-M | 1,991 | 27.8% | 656 / 729 / 798 | 538 / 609 / 535 | 13.21 [10.21, 16.29] |
| C3-D | 1,825 | 26.4% | 650 / 627 / 748 | 499 / 557 / 469 | 15.29 [12.16, 18.30] |

The assistant gained 142 and 98 questions on the two C3 panels when
combining rotations. It lost 123 on BoolQ. Neither system improved across
all six panels. On the 20,635 questions that fit both contexts in every
order, the corresponding combined counts were 7,163 and 6,238.
No exact tie occurred in an individual order or in the aggregate.

| Mean across six collections | Assistant | MiniMind 3 |
|---|---:|---:|
| Single order, letter and stop | 34.91% | 31.84% |
| Cyclic, letter and stop | 36.71% | 30.84% |
| Cyclic, letter alone | 36.92% | 27.52% |
| Earlier continuation of the actual option text | 39.14% | 32.80% |

The mean chance rate was 29.87%. MiniMind assigned very little mass to
the short answer form. For ARC-Challenge, its mean total probability
of *any* legal stopped letter across all orders was 0.40%, compared
with 99.06% for the assistant. Constraining the reply can obscure such
a difference. In unconstrained generation the assistant got both of
the first two orders right 900 times, versus 899 under the fixed
alphabet here. These results give no reason to replace the chat decoder.
Neither matching the answer format nor balancing the coordinates of
symbol codes makes the answer independent of order.

## What the extra passes cost

Each system evaluated 75,355 real prompts and scored 286,267 complete
letter responses. The assistant processed 61,622,391 input positions
in 606.9 s and MiniMind 74,089,916 in 460.2 s. Peak allocated device
memory was 2.18 and 0.92 GB respectively, with allocator reservations
of 18.13 and 16.32 GB. A single RTX 4090 D ran both in succession in
FP32. On 168 unbatched comparisons per model, maximum absolute score
differences were 0.000016 and 0.000056 nats. These timings depend on
the tokenizers, lengths and implementations. Prior data exposure
and training differ, and the two systems differ in parameter count.

* [Requests and source addresses](preparation.json), [prediction
  fingerprints](freeze.json) and [full results](result.json)
* [Separate verification](verification.json) from 572,534 responses,
  including 48 intervals and all per-collection aggregates
* [Scoring](../../../../research/score_stream_cycles.py),
  [reduction](../../../../research/grade_stream_cycles.py) and
  [independent recount](../../../../research/recount_stream_choice_cycles.py)
* [Proof of label cancellation](../../../../research/formal/StreamCycles.lean)
