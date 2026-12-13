# The character can be harder to find than its pictures

Of 256 illustrated questions in Chinese, the deployed spelling model
answered 183 with the requested name, pronunciation and drawings.
It opened the right page on 185. Replacing its title generator with an
82,882-parameter visual selector trained on additional requests from
Qwen brought these counts to 134 and 135. **The spelling model remains
the default.** The main loss occurred before the answer writer saw the
page.

## What the selector learned

The [registered comparison](plan.md) varies the source of the training
questions. A [local teacher](teacher.md) produced 12,288 candidate
requests with empty slots, of which 4,650 distinct frames were kept.
No evaluation answers went to the teacher. The [student](../../../../radial/stream_transferred.py)
learns to point at a contiguous region of the input glyph stream. Its
reading, if available, is the entire lookup key. The reference writer
has one attempt to emit text and addresses of the original drawings.
The teacher is absent from inference.

The two new fits shared 2,656,611 questions.
The [matched additions](data.json) used the same 1,048,576 target
assignments from 195,159 families per fit. They contained 68,197,828
cells in the control and 102,932,597 in the student. The [training
schedule](training.md) matched updates and padded positions, leaving
the amount of actual ink and the question distribution free to differ.
Each [fit](fit.json) made 57,928 updates and saw 14,820,748 examples
over four epochs. Validation on 103,916 requests selected epoch four
for both, at 0.05697 and 0.05852 nats respectively. Together the fits
took 1,109 seconds on one RTX 4090 D with 4.13 GB or less allocated.
The [teacher sampling](frames.json) and [full response generation](freeze.json)
are additional costs.

## New questions, some familiar drawings

The [enrolment](selection.json) fixed 1,650 requests. The illustrated
items use controlled wordings. They are not a survey of ordinary users.
None of the typed questions was repeated verbatim in the new fits.
The older answer writer had already encountered 255 of the 256 families
and 510 of the 512 target pictures. The 128 separate query drawings were
absent from that earlier adaptation. [Exposure records](exposure.json)
document the overlap.

| Outcome | Cases | Spelling | Varied | Boundary | Matched | Student |
|---|---:|---:|---:|---:|---:|---:|
| Illustrated, Chinese | 256 | 183 | 96 | 125 | 126 | 134 |
| Illustrated, English | 256 | 239 | 240 | 237 | 233 | 240 |
| Both questions answered | 256 | 169 | 85 | 113 | 113 | 123 |
| Chinese with a cited field | 256 | 161 | 86 | 113 | 113 | 121 |
| Drawing as subject | 128 | 78 | 78 | 78 | 78 | 78 |
| Both titles after subject replacement | 128 | 78 | 48 | 61 | 58 | 62 |
| Both choices of competing referent | 128 | 0 | 64 | 64 | 64 | 64 |
| Listed English search titles | 128 | 103 | 125 | 128 | 126 | 126 |
| **False returns** on unlisted search titles | 128 | 16 | 0 | 0 | 0 | 0 |
| DuReader titles | 114 | 74 | 89 | 78 | 80 | 81 |
| English origins, both query languages | 128 | 111 | 59 | 99 | 117 | 98 |

An illustrated success requires a natural stop, valid text, the head,
a recorded Mandarin pronunciation and both original pictures in the
requested order. A cited field also requires the right page and an
intact numbered excerpt. That excerpt can be a mnemonic. The measure
does not validate the full explanation. The title tasks measure only
identification. The older visual selectors used
[varied phrases](../phrases/) and [boundary training](../boundaries/).

Against matched training, the student gained 17 Chinese answers and
lost nine. The difference of 3.13 percentage points has a 95% paired
interval of −0.78 to 7.03. In English it gained seven and lost none,
2.73 points with interval 0.78 to 5.08. Against spelling, the Chinese
difference was −19.14 points with interval −26.56 to −11.72.
The student found all 256 English pages but missed 16 picture checks.
Five reversed the drawings. Neither new model reached 90% on the
two tests that change the referent. All five systems missed the page on
48 of 128 pictures. Improving the wording alone leaves the reading of
the drawing unresolved.

The [original tally](result.json) records 826 writer calls. When two
methods return the same page for one request, they share the complete
downstream emission. The [independent check](recount.json) reconstructed
8,250 selections, decoded all 3,200 illustrated attempts from the
action sequences and picture digests and reproduced all 704 paired
intervals. Earlier verification reopened the actual output pixels.
The paired intervals describe this question set and fixed weights.
They do not include variation over training seeds.

## A regression on 水

For “请解释水字的来历和读音，配上甲骨文和金文。” the spelling model proposed
水字 and opened no page. All four visual selectors proposed 水. The writer
then emitted shuǐ and both requested pictures in order.
The [separate replay](regression.json) used the expanded interactive
library after the evaluation. Selecting the better answer on this
example would conceal the main Chinese result.

[Training verification](verification.json) · [Scoring](../../../../research/grade_stream_question_transfer.py) · [Recount](../../../../research/check_stream_question_transfer.py)
