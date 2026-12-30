# Four questions about the same page

A source picture took up most of the [first visual exchange](../reading-conversation/). Each follow-up then reserved nearly a second full page for its question. With 6,144 positions, the notebook stopped before the third answer in every story. Sampling later questions at the original question resolution let the same 8B model finish all 400 intact requests. All 100 first answers retained their original feedback and image bytes.

[Design](protocol.md) · [Memory bound](budget.md) · [Replies](responses.json) · [Verification](seal.json) · [Scores](result.json) · [Independent recount](check.json)

The camera may use up to 384 visual positions for a question when the transcript already contains a source page. The page itself stays in history, together with earlier questions and the model's own feedback. The largest observed history per turn was 3,027, 3,477, 3,884 and 4,338 positions, respectively. The original page resolution remains available for a standalone input.

### Follow-up accuracy

The experiment reused the same 100 [CoQA](https://aclanthology.org/Q19-1016/) development stories, 20 from each of five domains. All turns two through four count, including a zero for an unavailable or unfinished answer. The comparison gives the new notebook's score minus each alternative. Intervals resample entire stories within domain 10,000 times without multiplicity correction. F1 uses the official annotator agreement convention.

| Reader and history | Follow-up F1 | Difference in percentage points (95% interval) |
|---|---:|---:|
| 8B, smaller question image in history | 85.60 | — |
| Same 8B, previous history layout | 28.48 | +57.11 [54.63, 59.49] |
| Same 8B, ask each question independently | 75.55 | +10.05 [6.13, 14.07] |
| Same 8B, history with another page | 9.71 | +75.89 [71.49, 80.08] |
| [Native Motion](../turn-memory/), same questions | 55.36 | +30.23 [24.78, 35.63] |

The previous layout could already answer the second question. There the change was from 85.45 to 86.06 F1. The gain over independent questions suggests that the retained conversation helps on these reused stories. The comparison with Motion includes differences in scale and training. The notebook used Qwen3-VL-8B-Instruct (8,825,805,226 parameters), alongside an 81,932,350-parameter visual reader. There was no new model training in this comparison.

The intact and exchanged conditions made 791 calls for 800 logical replies. The intact route completed 400, the exchanged route 386. A call took 0.59 s in the median and 2.15 s at the 95th percentile. Elapsed time was 815.45 s with 75.47 s of restoration. The largest recorded model allocation was 19.50 GB on one RTX 4090 D. The whole-board counter measured 156.23 kJ. All 2,000 score records and 36 paired intervals were independently checked. Images, transcripts, feedback and question-level grades stay private. The result concerns photographed, short-answer English conversations of four turns each. It does not test indefinite dialogue or establish general-domain accuracy.
