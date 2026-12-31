# What persists across a sequence of questions?

A series of questions gives a clue about which reader to use. Holding the inferred type of document constant gave **0.63 more word F1 points** than letting that type change at every question [0.28, 1.01]. Most of the gain came from English articles. Explicitly telling the system which reader to use still performed better.

[Protocol](protocol.md) · [Derivation and counterexamples](law.md) · [Training](fit.json) · [Decisions](decisions.json) · [Results](result.json) · [Check](check.json) · [Code](../../../research/question_evidence/)

## One visual classifier, two possible histories

The [earlier classifier](../question-policy/) chose which of two readers should answer. Joint searches for evidence and may decline. Motion carries an estimate of the next position and can also select a short reply. Both read the document. Only their selector works from question marks alone.

We replaced one score with four. One represents conversational stories and three distinguish questions from independent requests, articles and case records. The training material determines these labels. All other layers started from the same initial tensors as Binary. We trained all 530,340 weights in six passes through 256,493 questions. The 16,158 updates took 105.8 seconds on one RTX 4090 D. On 13,490 questions reserved from that training course, the single-turn task decision matched its label 11,762 times. Those labels describe the collection, not which reader would give a better answer.

**Fresh** pools the evidence for the three retrieval sources as each question arrives. **Persistent** keeps all three scores and pools only after applying the next question to each. They start with exactly the same decision. They gave different decisions on 219 later turns. **Displaced** uses another document’s questions to choose how to read the actual document. **Given** specifies the intended reader.

## Word F1 out of 100

| Collection | Turns | Binary | Fresh | Persistent | Displaced | Joint | Motion | Given |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC all | 1244 | 44.67 | 44.21 | 46.10 | 30.78 | 49.52 | 24.15 | 49.52 |
| QuAC first | 180 | 62.20 | 61.74 | 61.74 | 51.83 | 63.72 | 45.44 | 63.72 |
| QuAC later | 1064 | 41.71 | 41.24 | 43.45 | 27.22 | 47.12 | 20.55 | 47.12 |
| CJRC all | 1152 | 71.75 | 71.75 | 71.75 | 71.75 | 71.75 | 64.36 | 71.75 |
| CJRC first | 192 | 88.86 | 88.86 | 88.86 | 88.86 | 88.86 | 87.47 | 88.86 |
| CJRC later | 960 | 68.32 | 68.32 | 68.32 | 68.32 | 68.32 | 59.74 | 68.32 |
| CoQA all | 7983 | 74.83 | 74.90 | 74.90 | 63.33 | 29.74 | 75.89 | 75.89 |
| CoQA first | 500 | 81.08 | 79.80 | 79.80 | 74.17 | 51.65 | 85.36 | 85.36 |
| CoQA later | 7483 | 74.41 | 74.57 | 74.57 | 62.61 | 28.27 | 75.25 | 75.25 |

On QuAC, Fresh and Persistent start at 61.74 on the first turns. On follow-ups their scores separate to 41.24 and 43.45. Persistent removed a net 119 mistaken choices from Fresh there. All three learned selectors chose Joint throughout the Chinese cases. Giving the selector another document’s questions left that score unchanged too.

The next table subtracts the named comparison from Persistent. Intervals are paired 95% percentile intervals from ten thousand draws of article titles, case groups and stories. The last row gives each collection equal weight.

| Collection | Over Binary | Over Fresh | Over Displaced | Over Given |
| --- | ---: | ---: | ---: | ---: |
| QuAC | 1.42 [0.12, 2.83] | 1.89 [0.85, 3.04] | 15.32 [12.42, 18.27] | -3.42 [-4.85, -2.13] |
| CJRC | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| CoQA | 0.07 [-0.13, 0.30] | 0.00 [-0.14, 0.13] | 11.56 [9.81, 13.39] | -0.99 [-1.30, -0.70] |
| Equal mean | 0.50 [0.05, 0.97] | 0.63 [0.28, 1.01] | 8.96 [7.83, 10.11] | -1.47 [-1.96, -1.03] |

The equal mean is 0.50 points higher than Binary, with a lower limit of 0.05. Persistent also improves on Displaced. These are comparisons on reused panels. Questions on one article can depend on one another even after its source is known. The calculation illustrates what retaining a common source can do, with no assumption that the resulting odds are calibrated.

## What a switch costs

| Collection | Readable | Binary errors | Fresh errors | Persistent errors | Entries | Reader effect | State effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | 1244 | 279 | 347 | 228 | 102 | -3.27 | -0.16 |
| CJRC | 1152 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| CoQA | 7907 | 267 | 242 | 244 | 522 | -0.98 | -0.02 |

Errors compare the selected reader with the assigned task among readable questions. Entries count starts of Motion, including the first turn. The reader effect substitutes the selected reader for Given with full state. The state effect removes location memory on entry. Their sum gives the change in F1 from Given to Persistent, up to rounding.

We verified the original question registers and reused three recorded outcomes per readable turn. The [state identity](../conditional-reading/switches.md) permits this replay because attention for the next turn is formed before the current answer is shifted. Each of the 76 missing inputs scored zero. The selector needed 10.17 CPU seconds for all 10,303 calls including register conversion. This excludes page processing, answering and verification. An independent calculation checked all 28 intervals. In the inherited evaluator, balanced, pooled and other identify Persistent, Fresh and Displaced respectively.

The required lower limit against Given was above −3 on each collection. On QuAC the difference was −3.42 points [−4.85, −2.13]. Almost the entire deficit came from using the other reader. Entering Motion without the previous state cost just 0.16 points. We keep explicit reader choice in the application.
