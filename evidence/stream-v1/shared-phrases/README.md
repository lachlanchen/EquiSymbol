# Does sharing a phrase tell the model how to answer?

The policy learned to choose between two readers. One searches for an answer in the document and may decline. The other can use eight short replies and remember where it looked before. With no instruction about which reader to use, the order of marks shared by question and page mattered. Overall, giving the policy access to shared phrases added just 0.18 F1 points over [seeing the question alone](../question-policy/). The 95% interval was −0.23 to 0.59. We kept the user's choice of task.

[Protocol](protocol.md) · [Fit](fit.json) · [Choices](routes.json) · [Reconstruction](verify.json) · [Estimates](result.json) · [Checks](check.json)

## What the policy can see

For each question position, find the length of the longest consecutive run of marks starting there that occurs somewhere on the page. Unknown readings end the run. The policy receives each length up to 30 as an equidistant, balanced pattern of 32 signs. This lets it see where the question overlaps the page without exposing the rest of the page to the policy. Both readers still see the document. The experiment changes the input representation as a whole and does not isolate the contribution of equidistance.

The policy kept all 529,953 parameters and the same training schedule. We trained it for six passes over 256,493 turns, 16,158 updates in 100.23 seconds. The [scoring pass](../../../research/shared_phrases/routes.py) took 11.33 seconds. It reuses existing reader outputs. It does not measure the cost of answering a new question.

## Mean answer F1 out of 100

| Collection | Turns | Full page | Question | Shared runs | Reversed page | Task supplied |
|---|---:|---:|---:|---:|---:|---:|
| QuAC | 1,244 | 36.64 | 44.67 | 45.06 | 46.38 | 49.52 |
| CJRC | 1,152 | 71.75 | 71.75 | 71.75 | 71.75 | 71.75 |
| CoQA | 7,983 | 68.15 | 74.83 | 74.98 | 67.86 | 75.89 |

Page reversal changes the shared runs while keeping individual mark counts. It affects only the policy. On CoQA the correct order helped, whereas on QuAC the reversed input gave the higher score. With the three collections weighted equally, the gain over reversal was 1.93 points (1.38 to 2.48). The gain was 5.08 points over the full page (3.99 to 6.20) and 8.47 points over decisions from another document (7.31 to 9.66).

On QuAC the policy lost 4.46 points relative to specifying the task (−6.10 to −2.92). The lower limit missed the −3 point retention criterion. We kept all 76 failed CoQA inputs at zero. The 10,000 paired resamples keep questions from the same group together. The independent recount covered 31,137 scores and 36 intervals. All the comparisons reuse existing development collections. No new answer weights were trained.
