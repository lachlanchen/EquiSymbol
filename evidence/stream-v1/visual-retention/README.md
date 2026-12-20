# The reader changes its answer format when a question is printed

[Evaluation plan](protocol.md) · [Question sources](sources.json) · [Checked replies](freeze.json) · [All scores and intervals](result.json) · [Answer forms](form.json)

The reader sometimes made the right choice and then wrote too much. On 1,170 typed science questions the prediction update began **936** completed replies with the right choice label. Only **410** contained that label alone. For printed questions it began 850 replies correctly and followed the instruction in 833 of them. Printing helped on the strict score even as fewer replies began correctly.

Chinese arithmetic showed the opposite pattern. The question asked for a short calculation and a last line containing just the result. The prediction update gave the correct last number in 168 typed and 110 pictured replies. Only 139 and 19, respectively, gave it on a line of its own. **Both trained readers fail the planned retention test.**

## Complete, voluntarily stopped answers

Each entry shows **typed / pictured**. Both presentations used the same words. Neither came with a reference page. The image path used the usual visual instruction and a printed question. The typed path supplied its text. No instruction tells the writer which evaluation it is taking.

| Requirement | Frozen reader | Answer update | Answer and prediction |
|---|---:|---:|---:|
| ARC Challenge, just the label /1,170 | 1 / 17 | 388 / 834 | 410 / 833 |
| Chinese MGSM, final number alone /250 | 55 / 64 | 135 / 18 | 139 / 19 |
| IFEval, every strict check /64 | 28 / 24 | 28 / 21 | 30 / 23 |
| IFEval, every loose check /64 | 29 / 24 | 29 / 21 | 32 / 23 |

For the prediction update, 349 science questions, 16 maths problems and 16 instruction prompts passed **both** presentations. Picture minus typed was +36.2 percentage points for science (paired 95% interval +32.8 to +39.4) and −48.0 for maths (−54.4 to −41.6). The picture maths change against the frozen reader was −18.0 points (−24.0 to −12.4). The instruction intervals also extend below the −5 point retention margin. Passing an instruction checker gives no assurance that an explanation is true.

## How much of the difference is in the wording?

The [separate check](../../../research/visual_retention/diagnose.py) reproduces every strict science and maths outcome from the original labels and visible replies. After grading we examined the initial label on science questions, allowing an immediate space or common separator after it. In this check the frozen, answer and prediction models got 894, 938 and 936 initial labels right from typing and 746, 856 and 850 from print. A correct first letter can precede contradictory prose. The planned last-number check on maths gave 158, 163 and 168 from typing and 77, 105 and 110 from print. No shorter answer has replaced the emitted one.

## Coverage and cost

The screen found no direct question matches in the 32,768 adaptation examples. Two earlier exclusions remained out of the science panel. The same project previously used 120 science questions, 100 maths questions and all 64 instruction prompts. Among the additional 1,050 and 150 questions the prediction update scored 364 / 748 and 84 / 11. Exposure to these public tasks in pretraining remains unknown. These are repeated measurements.

Each reader received all 1,484 typed requests. One instruction prompt could not be printed and counts as a miss in each image column. All 8,901 issued replies replayed through the glyph channel before scoring. In groups of up to 16 on one RTX 4090 D, production took [364.0](untouched.json), [324.2](answers.json) and [330.1](predict.json) seconds, respectively. The three runs made 158,302, 88,704 and 90,458 decisions with 526, 119 and 123 caps. Peak allocation was 5.56 GiB or less. Different lengths and batch padding affect these timings.

The next learning comparison should test whether a request can impose the same answer form through both routes. It must also check the answers themselves, preserve free writing and keep this comparison intact.
