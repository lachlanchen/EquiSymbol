# Finding the character in an illustrated request

The same written character can name the subject of a question or occur in its surrounding text. A selector given four statistics about this distinction recovered **97 of 128 complete Chinese answers** on new wordings. The previous visual selector recovered 95. The result was compatible with changes of −2.34 to +6.25 percentage points. It did not meet the [criterion for replacing the deployed spelling system](protocol.md).

## What changed

The [original student](../question-transfer/) reads the question as ink. An additional linear map with 256 parameters lets it see how often each mark in the training material lies inside a requested title and how often it appears elsewhere. Counting only the other seven folds keeps the identical pictured question out of its own counts. Other questions can involve the same subject. Of 27,292 observed shapes, 25,459 occurred in both roles. We use all training counts for evaluation.

The question reader now has 83,138 weights, 336,320 bytes in the selected checkpoint and a separate 1,091,680-byte count table. The memory is larger than the selector. Both are needed at inference. Neither size includes the illustrated collection, its index, the camera or the answer writer. The spelling system is a larger comparator with a different interface.

The [four-epoch run](fit.json) made 57,928 updates over 14,820,748 presentations. The fourth epoch had the lowest validation loss and located 102,091 of 103,916 titles on its development task. The transfer question is whether a reader can still find the name and return the right pictures in unfamiliar requests.

## New wordings and earlier requests

The [additional panel](panel.json) contained 896 controlled requests from 384 families. The 128 illustrated subjects were new to these evaluation panels. All 128 had pictures available to the answer writer in training (123) or development (5). The new wording was absent from the selector training inputs. The selector had seen the complete title as a target on other questions for 123 of these families. This is a test of phrasing and selection on familiar material.

A complete illustrated answer had to contain the name, an accepted pronunciation and exactly two matching picture actions in the requested order, avoid invalid marks, end naturally and decode to valid UTF-8. A citation adds the requirement of recovering the right page and citing recognized evidence from it. These checks do not establish that every sentence of an origin account is correct.

| New panel, out of 128 | Speller | Prior visual | Counts disabled | With counts |
|---|---:|---:|---:|---:|
| Chinese title | 74 | 96 | 0 | 98 |
| Complete Chinese answer | 73 | 95 | 0 | 97 |
| Complete Chinese answer with citation | 67 | 89 | 0 | 91 |
| Complete English answer | 126 | 126 | 0 | 126 |
| Complete answer in both languages | 73 | 94 | 0 | 96 |
| Both titles after changing the subject | 59 | 96 | 0 | 94 |
| Both titles with competing candidates | 0 | 67 | 0 | 115 |
| Listed English titles recovered | 104 | 127 | 12 | 128 |
| False returns for absent titles, lower is better | 5 | 0 | 92 | 0 |

The new reader gained five complete Chinese replies and lost three relative to the prior visual model. It gained 49 and lost 25 relative to the spelling route (+18.75 percentage points, 95% interval +4.69 to +32.81). The largest change against the prior visual selector was in competing candidates (+37.5 points, +31.25 to +42.97). Its 115/128 was still one short of the required 90%. Subject changes were less reliable. Turning off the new input in the already trained network caused a severe loss. This intervention measures dependence on the input and cannot replace the comparison to a separately trained reader.

The [earlier 1,650 requests](../question-transfer/selection.json) had already informed development. On them the reader gained 38 and lost one complete Chinese reply relative to the earlier student (+14.45 points, +10.16 to +19.14). This much larger advantage did not repeat on the new wordings.

| Earlier panel | Speller | Prior visual | Counts disabled | With counts |
|---|---:|---:|---:|---:|
| Complete Chinese, 256 | 183 | 134 | 8 | 171 |
| With citation, 256 | 161 | 121 | 7 | 156 |
| Complete English, 256 | 239 | 240 | 0 | 240 |
| Opposed choices, 128 | 0 | 64 | 0 | 64 |
| Subject changes, 128 | 78 | 62 | 0 | 78 |
| English word origins, title only, 128 | 125 | 108 | 0 | 112 |
| Chinese word origins, title only, 128 | 114 | 117 | 37 | 128 |
| Pictures, complete reply, 128 | 78 | 78 | 78 | 78 |

## Cost and verification

On a single RTX 4090 D, training took 521.73 seconds with 4.07 GiB of allocated device memory. The [joint evaluation](freeze.json) took 1,470.78 seconds across the four routes. The device counter registered 80.76 and 154.33 kJ in the measured windows, including any other activity on the same board. It excludes host energy. Across 2,546 requests the selector calls alone took 100.08 seconds for spelling, 15.43 seconds for the earlier model and 15.45 seconds with counts. These sums exclude image intake and writing. The [CPU lookup alone](lookup.json) took 4.80 seconds across 103,916 development inputs (4,673,940 positions). Its median was 41.0 microseconds per question, with a 95th percentile of 91.7 microseconds. The table restored in 7.3 milliseconds. Its four outputs matched the training implementation exactly at every position.

The four conditions shared the downstream writer only on the identical question and identical returned entry. The [score report](result.json) uses paired family resampling with 10,000 draws, grouping linked pairs. Both original controls reproduced all 1,650 literal and field scores. An [independent replay](audit.json) checked all 10,184 condition records and 858 intervals, with zero interval drift. The originals, answer ledgers and count table remain private.

[Training inputs](counts.json) · [Encoder](../../../../radial/stream_ink_counts.py) · [Training](../../../../research/train_stream_count_titles.py) · [Scoring](../../../../research/grade_stream_count_titles.py) · [Original-field checks](../../../../research/check_stream_count_titles.py)
