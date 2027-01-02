# What can a camera read without seeing the whole letter?

The camera that scores letters by their parts read **6,235 of 6,252** positions bearing six letters absent from both training streams. The camera with a separate output for each letter read none of those positions correctly. Whole passages give a different answer. Sharing parts improved German and Spanish transcription, while Vietnamese lost thousands of spaces.

[Comparison plan](protocol.md) · [Training sources](training.md) · [Score identity](identification.md) · [Page geometry](printing.md) · [Workstation checks](workstation.md)

## Two ways to score the same frame

A camera reading *München* has to distinguish ü from u. The camera called Flat learns a score for each letter. Parts adds two scores, one for the base and one for the entire group of combining signs. Both normalize once over the same alphabet, with a single blank. Both learn to align a printed line with its transcript. Neither receives letter boxes.

We removed **ó ü à ả ế ợ** from all camera training, including the extra letter practice. All six retain a path of length three through letters present in ordinary training sentences. At a fixed visual state, the [log odds relative to blank](identification.md) for ü must equal those for u minus those for a plus those for ä in Parts. A path gives a unique missing score exactly when the endpoints are connected. This identity constrains a scorer at one state. Whether the camera learns a useful state from new pixels is a separate question.

Both newly initialized cameras started from the same visual layers and saw the same 1,048,576 lines with the same distortions, verified by [ordered digests](match.json). Each took 16,384 updates. The course mixed 786,432 windows of real training text with 262,144 strips of balanced letter practice. For Vietnamese, 131,072 draws came from only 13,974 distinct starts. Repeated windows contribute no extra linguistic variety.

| Training | Readout | Parameters | State bytes | Wall s | GPU GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 82,604 | 2,047,180 | 8,205,328 | 181.7 | 0.88 | 0.0119 |
| Parts | 39,565 | 2,004,141 | 8,040,180 | 183.5 | 0.88 | 0.0122 |

The smaller readout removes 43,039 parameters (2.10% of this camera). State bytes include fixed indices. The language body and page reader are shared. These sizes describe only the camera.

## Reading unfamiliar type

We took 128 questions from different titles in each of the three languages of [MLQA development](https://aclanthology.org/2020.acl-main.653/). Both the question and its passage were rendered as ordinary proportional print in Liberation Sans and Liberation Serif. We held both faces back from the camera. All 384 question–passage pairs remain in the scores. Shared question IDs span languages and we compare languages separately. The trained language body may know these articles and letter forms.

| Language | Reader | Characters | Edits | Edits per 100 | Fields exact | Held matched | Held total | Missing fields |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Flat | 116,764 | 1,536 | 1.315 | 196 / 512 | 0 | 466 | 0 |
| German | Parts | 116,764 | 655 | 0.561 | 329 / 512 | 465 | 466 | 0 |
| Spanish | Flat | 132,280 | 2,898 | 2.191 | 101 / 512 | 0 | 890 | 0 |
| Spanish | Parts | 132,280 | 1,448 | 1.095 | 216 / 512 | 890 | 890 | 0 |
| Vietnamese | Flat | 133,616 | 10,383 | 7.771 | 10 / 512 | 0 | 4896 | 0 |
| Vietnamese | Parts | 133,616 | 10,980 | 8.218 | 55 / 512 | 4880 | 4896 | 0 |

For German, the edit rate fell from 1.32 to 0.56 per 100 characters. In Spanish it fell from 2.19 to 1.09. Vietnamese rose from 7.77 to 8.22. A [post hoc count](spacing.json) found that 10,238 of the 10,980 Vietnamese edits in Parts deleted a space, compared with 4,704 of 10,383 in Flat. Removing all spaces from both sides and aligning again left 728 edits with Parts and 5,672 with Flat. Removing spaces erases real word boundaries. These diagnostic counts leave the primary result unchanged.

The counts below pool positions across the two views. Base and Accent count presentations within other training letters. Correct means retained by a minimum edit alignment. Changed and Deleted record the other two ways an input letter can align. Read counts every appearance of that letter in the prediction, including insertions.

| Letter | Base shown | Accent shown | Present | Flat correct | Parts correct | Parts changed | Parts deleted | Parts read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ó | 1,240,678 | 475,663 | 1582 | 0 | 1582 | 0 | 0 | 1582 |
| ü | 955,517 | 210,427 | 480 | 0 | 479 | 1 | 0 | 479 |
| à | 1,716,865 | 188,114 | 2336 | 0 | 2334 | 2 | 0 | 2334 |
| ả | 1,716,865 | 178,983 | 502 | 0 | 500 | 0 | 2 | 500 |
| ế | 2,216,302 | 110,751 | 824 | 0 | 812 | 0 | 12 | 812 |
| ợ | 1,240,678 | 50,260 | 528 | 0 | 528 | 0 | 0 | 528 |

## Can the writer answer from those readings?

We restored the [same page writer](../answer-runs/) with its frozen reading update. To the 10,120-mark version we added 200 writable shapes and 1,248 possible actions, using existing embedding rows or the mean of existing pieces. The reader could quote an interval of the proposed reading or decline. Every shaped output has a stream of its own. We kept the original source crops alongside the camera's proposed marks in each cited interval.

| Language | View | Requests | Present | Exact | Located | Text only | Word F1 | Declined | Limit | No input |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Typed | 128 | 127 | 48 | — | — | 0.564 | 28 | 0 | 0 |
| German | Flat | 256 | 224 | 81 | 81 | 0 | 0.525 | 65 | 0 | 0 |
| German | Parts | 256 | 244 | 91 | 91 | 0 | 0.557 | 57 | 0 | 0 |
| German | Next article | 256 | 0 | 0 | — | — | 0.002 | 252 | 0 | 0 |
| Spanish | Typed | 128 | 124 | 44 | — | — | 0.597 | 18 | 1 | 0 |
| Spanish | Flat | 256 | 181 | 66 | 66 | 0 | 0.538 | 45 | 0 | 0 |
| Spanish | Parts | 256 | 207 | 70 | 70 | 0 | 0.570 | 38 | 1 | 0 |
| Spanish | Next article | 256 | 2 | 0 | — | — | 0.000 | 256 | 0 | 0 |
| Vietnamese | Typed | 128 | 127 | 47 | — | — | 0.637 | 14 | 0 | 0 |
| Vietnamese | Flat | 256 | 138 | 56 | 56 | 0 | 0.459 | 38 | 2 | 0 |
| Vietnamese | Parts | 256 | 116 | 53 | 53 | 0 | 0.434 | 37 | 2 | 0 |
| Vietnamese | Next article | 256 | 2 | 0 | — | — | 0.001 | 252 | 0 | 0 |

Present means that some accepted answer occurs in the proposed passage. Exact requires a natural stop and agreement after Unicode composition and space normalization. Located also requires at least 0.8 intersection over union between the printed nonspace centres inside the returned boxes and one exact occurrence. Text only counts exact strings that failed location. Typed and Next article have no location grade. Next article uses the question with a different pictured passage. Word F1 keeps accents, case and punctuation. Limit counts capped outputs. No input includes failed readings and overlength inputs.

Every exact answer from either camera met the location threshold. The German gain of ten came from one fewer success on sans serif and eleven more on serif. In Vietnamese the proposed text contained a reference answer on 116 of 256 views, down from 138. All three typed scores were below 40%. Correct access to letters addresses only one source of errors.

## What changed on the same article?

| Language | Fewer edits per 100 | More exact (pp) | More located (pp) | Over next article (pp) |
| --- | ---: | ---: | ---: | ---: |
| German | 0.755 [0.666, 0.844] | 3.91 [0.39, 7.81] | 3.91 [0.39, 7.81] | 35.55 [27.73, 43.37] |
| Spanish | 1.096 [0.991, 1.203] | 1.56 [-2.73, 5.86] | 1.56 [-2.73, 5.86] | 27.34 [19.92, 35.16] |
| Vietnamese | -0.447 [-0.715, -0.166] | -1.17 [-5.08, 2.73] | -1.17 [-5.08, 2.73] | 20.70 [14.45, 27.34] |

Parts is compared with Flat except in the last column, which compares Parts to itself with the next article. Positive values favour Parts. Brackets give 95% percentile intervals from 10,000 paired article resamples, keeping both faces together. Each language uses 128 titles. We count answer changes in percentage points. The last two columns of the next table count titles with an exact, located reply in both views.

| Language | Exact gains | Losses | Located gains | Losses | Both faces Flat | Both faces Parts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German | 14 | 4 | 14 | 4 | 35 | 42 |
| Spanish | 13 | 9 | 13 | 9 | 29 | 32 |
| Vietnamese | 10 | 13 | 10 | 13 | 20 | 20 |

Only German had a strictly positive lower bound for the gain in located answers. All 768 next-article controls failed exact answer. This demonstrates dependence on the supplied page for this score. The study missed its three-language visual and answer criteria, and the letter camera remains an experimental option.

Requests with a withheld letter anywhere on the passage or question can differ from the rest in more than that letter. The subset without one gives an additional check for costs on other forms. Every selected Vietnamese request contains a withheld letter.

| Language | Held present | Titles | Characters | Flat edits | Parts edits | Flat located | Parts located |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Yes | 90 | 91,100 | 1298 | 510 | 58 | 66 |
| German | No | 38 | 25,664 | 238 | 145 | 23 | 25 |
| Spanish | Yes | 113 | 121,730 | 2756 | 1335 | 60 | 66 |
| Spanish | No | 15 | 10,550 | 142 | 113 | 6 | 4 |
| Vietnamese | Yes | 128 | 133,616 | 10383 | 10980 | 56 | 53 |
| Vietnamese | No | 0 | 0 | — | — | — | — |

| Language | Face | Flat edits | Parts edits | Exact Flat | Exact Parts | Located Flat | Located Parts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Sans-Regular | 585 | 243 | 44 | 43 | 44 | 43 |
| German | Serif-Regular | 951 | 412 | 37 | 48 | 37 | 48 |
| Spanish | Sans-Regular | 1132 | 628 | 36 | 36 | 36 | 36 |
| Spanish | Serif-Regular | 1766 | 820 | 30 | 34 | 30 | 34 |
| Vietnamese | Sans-Regular | 5569 | 6010 | 29 | 23 | 29 | 23 |
| Vietnamese | Serif-Regular | 4814 | 4970 | 27 | 30 | 27 | 30 |

## Reopening an answer

We reopened the complete inventory of 10,320 marks. On the 2,688 scheduled requests the verifier examined 2,688 model decisions and matched 1,588 written outputs to the saved citations. Reentry proves exact transport of the chosen marks even when the answer is wrong. The [second calculation](check.json) independently checked 15 intervals.

We then used the actual workstation interface, including a narrow phone viewport. The desktop and phone ran the [same six notices](workstation.md) with a change of destination. These authored examples are separate from the article comparison.

| Example | Destination | Read from image | From text | Answer reopened |
|---|---|---|---|---|
| de-0 | München | München | München | Yes |
| de-1 | Köln | Köln | Köln | Yes |
| es-0 | Córdoba | Córdoba | Córdoba | Yes |
| es-1 | León | León | León | Yes |
| vi-0 | Huế | Huế | Huế | Yes |
| vi-1 | Hà Nội | Hà Nội | Hà Nội | Yes |

The original and repeated requests agreed on every recorded field for 36 of 36 desktop checks using the first four titles per language, each shown twice and typed once. The four earlier desktop and phone controls agreed with their original records. The browser contacted only the local service.

The desktop and phone layouts both returned and reopened all six destinations. [The first Vietnamese notice](examples/desktop-vi-0.png) produced [Huế](examples/desktop-vi-0-answer.eqr). [The changed notice](examples/desktop-vi-1.png) produced [Hà Nội](examples/desktop-vi-1-answer.eqr). The 24 camera replays against the saved article runs covered 10,762 source crops. Run `tools/ilm-reading-letters` on the training workstation and select **Accented Latin print**. Reopen a saved answer with the same camera option.

## Resources

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [population](population.json) | 62.4 | 62.1 | 1.65 | — | — |
| [batches](batches.json) | 8.7 | 8.6 | 1.13 | — | — |
| [flat](flat.json) | 181.7 | 181.1 | 1.97 | 0.88 | 0.0119 |
| [parts](parts.json) | 183.5 | 182.8 | 1.82 | 0.88 | 0.0122 |
| [match](match.json) | 12.9 | 12.2 | 1.67 | 0.15 | 0.0002 |
| [print](print.json) | 63.0 | 62.9 | 0.60 | — | — |
| [capture](capture.json) | 406.2 | 405.8 | 0.92 | — | — |
| [replies](replies.json) | 286.1 | 269.5 | 9.01 | 10.19 | 0.0127 |
| [reopen](reopen.json) | 188.4 | 187.7 | 1.57 | — | — |
| [result](result.json) | 14.8 | 14.7 | 1.89 | — | — |
| [check](check.json) | 2.3 | 2.3 | 0.28 | — | — |
| [browser](browser.json) | 91.5 | 49.0 | 9.09 | 9.59 | 0.0023 |

Each stage ran alone on one CPU core without swap. GPU stages used a single RTX 4090 D. Energy includes the entire board for each measured interval. We kept 2,688 scheduled requests, storing 1,892 distinct files in the output archive. The response stage includes restoration, batched inference and saving answers. It is a different workload from a single interactive question.

A camera that assigns one score to each whole letter gets no positive examples for an excluded output. This severe test of compositional transfer gives no estimate of the difference under full letter coverage. The registration and independent checks concern one pair of fits, horizontal machine print and these languages. Hidden spaces can join two words even when their letters are clear.

Sources and licences for the three Universal Dependencies training collections are in the [training record](training.md). The public [application examples](examples/) contain the separate short notices. MLQA material, answer strings and updated weights remain local.
