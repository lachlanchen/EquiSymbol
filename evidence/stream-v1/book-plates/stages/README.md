# A page heading cannot identify an individual drawing

A page on the evolution of a character can carry several forms of the same word. The second box sometimes shows 战国文字 or 古玺文 in place of 金文. Empty rows also change the rank of every later drawing. The reader therefore keeps a separate rectangle for the caption beside each display form. It never converts the drawing to the page heading.

A 39,304-parameter convolutional network reads only that neighboring patch. It sees neither the drawing nor its place in the column. A second network of the same size sees only the drawing. Both learned from 467 individually reviewed examples on 67 pages, including one damaged caption marked unknown. The same 201 background examples accompanied each fit. Development on 16 other pages selected a checkpoint by negative log likelihood. The caption reader used a .70 acceptance threshold, selected by F1. It retained the original caption crop on abstention. The drawing control used its highest scoring class. Both keep a background class.

## Returning the right form with its printed name

Both groups used whole scans from 汉字演变五百例 and the supplement to 汉字演变五百例及续编. Neither group contributed caption examples to training or selection. These pages had already been reviewed for geometry and common subjects. The references are visual model readings with a second look at uncommon captions, without human adjudication. A hit requires both a one-to-one rectangle match at intersection over union .50 and the right caption. Undetected drawings and labels unseen during training stay in the denominator.

| Evidence available | First 24 pages · 165 forms | Additional 31 pages · 213 forms |
|---|---:|---:|
| Caption beside the drawing | **155** | **206** |
| Drawing alone | 104 | 134 |
| Rank given column length | 128 | 198 |
| Same captions displaced by one row | 1 | 1 |
| Matched rectangle regardless of caption | 163 | 210 |

The caption reader made 157 and 207 assertions. Precision was 98.7% and 99.5%. Every required name was right on 17/24 and 25/31 pages. Compared with the rank control, the mean increase in correct forms per page was 1.13 (paired 95% interval 0.21 to 2.21) and 0.26 (−0.03 to 0.77). The second comparison remains uncertain. Both groups passed the [prior label criteria](design.md).

The three wrong labels were consequential. The reader turned 古陶文 and 战国文字 into 甲骨文 and 秦简文 into 简化字. Four first-group captions and one additional caption had no training example. No classifier of this fixed set can name them reliably. The output must preserve the actual label pixels. The name describes a book caption and carries no independent verification of chronology.

## Recovering a column amid extra marks

Keeping a vertical cluster within a page instead of rejecting the entire page recovered three correct subjects and lost none. The original strict routing check gave 21/24 and 29/31, including alternate spellings. With the added grouping, the counts reached **22/24 and 31/31**. Two mistaken subjects remain. No column was accepted on any of the 60 comparison pages from the other two books. The [earlier subject test](../subject/README.md) with a known page type is a separate measurement. The stream retains unassociated drawings.

Training both networks took 65.4 s on one CPU core. The selected caption state occupies 160,976 bytes. Applying it to an already located column took a median 3.16 and 3.13 ms per page. This excludes page orientation, locating forms, subject reading and language generation.

[Reference counts](references.json) · [Fit](fit.json) · [Predictions fixed before grading](freeze.json) · [Results by label and page group](result.json) · [Reader](../../../../radial/stream_caption.py) · [Recount](../../../../research/grade_stream_caption.py). The images, labels by page and crop-trained states remain local.
