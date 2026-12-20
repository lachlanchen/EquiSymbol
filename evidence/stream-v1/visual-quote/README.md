# How much of the right answer fits in a visual quotation?

[Plan](protocol.md) · [New articles](sources.json) · [Training](fit.json) · [Original returns](read.json) · [Verification](closure.json) · [Development](earlier.json) · [Further articles](further.json) · [Writing comparison](../asked-to-copy/)

A visual reader can answer with a region of the page without recognising a single letter. We supplied the same printed page twice, each time with a different question. For each question the model returned a three-row by seven-column window of merged visual positions, mapped back to the original pixels. A successful article required **both** windows to contain at least half of their own answer's printed character area and strictly more of it than the other window. Identical windows never pass.

On 86 additional English articles, the chosen projection passed on **39**. It returned about 4.51% of the page per question and captured an average 62.67% of the measured answer area. A uniformly placed window would capture 5.22% in expectation. Out of 172 pictured questions the selected window contained at least half the answer 110 times and all of it 56 times. A high area score can still give a reader an incomplete phrase. We keep the projection experimental.

## Predicting a place and predicting a representation

The same 262,144 parameters project the last prompt state and the visual page states onto a 64-dimensional sphere. Each output uses only the prefix through the first 18 language layers. Place learns a distribution over the cells covered by the given answer. Predict learns the corresponding weighted mean of the visual vectors. The combined model minimises their combined loss. All three use training answer locations. [The formal analysis](principle.md) explains why accurate prediction of a mean can leave positions undecided.

| Panel and question language | Articles | Place | Predict | Both | Write | Follow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, English | 128 | 39 | 43 | 39 | 0 | 43 |
| Development, Chinese | 82 | 16 | 19 | 16 | 0 | 17 |
| Development, Spanish | 64 | 15 | 16 | 14 | 0 | 14 |
| Development, German | 64 | 16 | 14 | 15 | 0 | 12 |
| Further, English | 86 | 39 | 35 | 41 | — | — |
| Further, Spanish | 6 | 1 | 1 | 0 | — | — |
| Further, German | 9 | 0 | 0 | 0 | — | — |

These are counts of articles passing with **pictured questions**. The two [earlier writers](../follow-ink/) use their first decision map at the same area budget. An inaccurate location can accompany a correct written reply. Typed versions and every original comparison are retained in the [first](earlier.jsonl.gz) and [second](further.jsonl.gz) ledgers.

With English and Chinese weighted equally, Predict exceeded Place by 3.39 percentage points on development (paired 95% article interval −1.17 to 8.00). The comparison did not meet the selection rule. Place exceeded Write by 24.99 points (19.38 to 30.87), yet missed the absolute majority threshold in both languages. On further English articles Predict trailed Place by 4.65 points (−11.63 to 2.33). These tests do not establish an advantage for the visual representation loss. The later Spanish and German samples are too small for that inference. No additional Chinese articles qualified.

## What the projection costs

We reused the [868-second prefix calculation](../follow-ink/prefix.json) and a fixed 2,127,532,032-parameter Qwen3-VL-2B-Instruct. The three fits shared 13,888 training presentations and made 3,472 updates each. Together their update loops took 14.40 s, with a full fit process time of 51.08 s on one RTX 4090 D. A projection occupies 1,048,744 bytes. The readback over 1,756 pictured or typed requests took 133.98 s including saving results. Median times per request were 46.28 ms for the shared network calculation and 1.25 ms for the three projections together. This is a different task from producing a written answer.

In the first archive check the verifier traversed sorted JSON keys instead of the [binary writer's order](../../../research/visual_quote/read.py). The corrected [check](../../../research/visual_quote/closure.py) verified contiguous addresses, every distribution and 5,268 visual returns against their original crops before scoring. No responses changed. All further articles and prompts were fixed before prediction, with translations sharing known question identifiers excluded. They are rendered [MLQA](https://github.com/facebookresearch/MLQA) paragraphs. Transfer to photographs is unmeasured. Unknown pretraining overlap remains possible.
