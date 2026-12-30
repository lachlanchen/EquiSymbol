# The page stayed in memory but the third question did not fit

A full visual conversation with the 8B companion returned **200 of 400 answers** on the [same 100 illustrated CoQA stories](protocol.md). Each story had four photographed questions. Every first and second answer stopped normally. Each third question exceeded the transcript limit, leaving the fourth unavailable. These are failures of the application. All remain in the denominator.

| Treatment | Usable of 400 | First F1 | Later F1 | All F1 | All exact |
|---|---:|---:|---:|---:|---:|
| Keep page and full history | 200 | 84.41 | 28.48 | 42.47 | 36.19 |
| Keep page, clear history | 399 | 84.41 | 75.55 | 77.76 | 63.88 |
| Replace page, keep full history | 195 | 5.14 | 3.93 | 4.23 | 2.50 |

The [per-turn scores](result.json) use leave-one-annotator-out agreement over the printed responses. The first two branches have identical first answers. Relative to asking each question separately, using history cost **47.06 F1 points** on later questions (95% paired limits −51.39 to −42.51). Relative to a substituted page it gained 24.56 points (21.77 to 27.05). A successful single reply does not measure whether a user can finish a conversation.

The [32M Motion reader](../turn-memory/) on the [identical page and question pictures](../turn-memory/link.json) returned all 400, scoring 56.57 F1 overall and 55.36 later. It trailed the companion with a fresh question each time by 20.18 points on later turns (−26.46 to −13.95). The methods differ in training and what they can write. On the full development set, Motion received typed questions with clean print. Those scores cannot substitute for this test of photographed questions.

## Why the conversation ended

The first turn fit a page and question into 2,815–2,977 input positions. The page budget was 2,560 positions and the question budget 384. On the second turn the page was already present. The [request compiler](../../../equisymbol/visual_dialogue/sightline.py) sized the remaining picture as a full sheet. That second input appended another 2,422–2,582 positions before generation. A third such photograph could no longer fit inside the [6,144-position limit](../../../equisymbol/visual_dialogue/sightline_session.py).

[One GPU run](responses.json) took 1,200.26 s including 78.39 s to load, with 221.34 kJ measured for the whole board. The 1,200 logical records comprised 698 submitted requests, 100 reused first turns and 402 unavailable turns. [Output verification](seal.json) checked 6,380 actual decisions and five invalid follow-ups after reset. The [independent recount](check.json) checked all 1,200 grades, 2,520 numerical comparisons and four intervals. These are archived development examples. Their pictures, individual answers and questions remain local.
