# Let the question choose the reading task

When the model had to decide how to read, hiding the page from the decision improved answer F1 by 4.90 points (95% interval 3.82 to 5.99), weighting three collections equally. The reader still needed the page to answer. The gain concentrated on questions about Wikipedia articles.

[Plan](protocol.md) · [Invariance of the selector](invariance.md) · [Fit](fit.json) · [New choices](routes.json) · [Independent replay](verify.json) · [Results](result.json) · [Recount](check.json) · [Code](../../../research/question_policy/)

## What can be measured without writing the answers again?

We kept the two original readers at full precision. Joint searches for a quotation or declines. Motion can retain a previous location or use its learned answer inventory. The [earlier selector](../conditional-reading/) estimated which task the user wanted from the document and question. For the new selector we replaced the document with the same single blank address on every trial. The image of each question remains. We retrained all 529,953 classifier parameters with the same source labels, initialization and order, taking 16,158 updates over six passes. The fitting job took 106.69 seconds. Within one document we accumulate scores up to the current question, resetting on a new page. Selection never uses the benchmark label.

Changing the document at 10,303 valid turns left the new scores unchanged. There were 76 failed turns, all retained at zero credit. We fixed all choices before computing any answer scores. For these routes only the current choice and whether Motion inherited a location affect which of the [recorded outcomes](../conditional-reading/switches.md) applies. We reconstructed both the intended and displaced paths and independently checked the sum as a change of reader plus a change of memory. All 20,758 scores and 28 paired intervals agreed within 3 × 10⁻¹⁶. This gives an accuracy comparison on familiar development pages. We measured no new end-to-end speed.

## What went right and wrong

| Collection | Turns | Task given | Page and question | Question only | Displaced | First | Later |
|---|---:|---:|---:|---:|---:|---:|---:|
| QuAC | 1,244 | 49.52 | 36.64 | 44.67 | 31.36 | 62.20 | 41.71 |
| CJRC | 1,152 | 71.75 | 71.75 | 71.75 | 71.75 | 88.86 | 68.32 |
| CoQA | 7,983 | 75.89 | 68.15 | 74.83 | 64.00 | 81.08 | 74.41 |

Entries are answer F1 points. Task given uses Joint for QuAC and CJRC and Motion for CoQA. Displaced moves the new selector's scores between documents while leaving the actual reading task intact. First and Later split the question-only treatment. We used 10,000 paired resamples of article titles, case headings and stories. Over the displaced control the gain was 8.05 points (6.89 to 9.23). Against the given task it was −1.97 (−2.53 to −1.45).

| Source | Agreed before and after | Newly right | Lost | Wrong twice |
|---|---:|---:|---:|---:|
| QuAC | 451 | 514 | 140 | 139 |
| CJRC | 1,152 | 0 | 0 | 0 |
| CoQA | 6,479 | 1,161 | 111 | 156 |

This table compares **task choices** on readable questions, independently of answer accuracy. On the CoQA Wikipedia subset there were 1,087 newly right and 14 lost choices. Of 9,429 distinct visual questions, 22 had conflicting task labels. A lookup built with the labels of this very sample could match at most 10,280 of 10,303 choices from the current question alone. Such a table would not estimate new-page performance. The running selector can depend on previous questions.

The advance rule failed on QuAC. The new selector lost 4.85 points against Joint (−6.50 to −3.33), exceeding the permitted loss of three. Retain the explicit choice. This result supports a design distinction between the question used to decide how to read and the evidence used to answer it.
