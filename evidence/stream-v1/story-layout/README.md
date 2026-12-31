# Reading the stories excluded for line breaks

[Design](protocol.md) · [Source count](source.json) · [Rendered input and output checks](seal.json) · [Results](result.json) · [Independent recount](check.json)

On 226 additional passages the reader gave 170 right answers from 452 questions in print. The same questions with the next passage in place of the right one gave just one. Two fonts that imitate handwriting exposed a gap between recognising a character and answering a question.

## A missing page can be a layout error

The earlier [writing experiment](../grid-crossing/) accepted 71 of 300 M2QA Chinese creative writing passages. It tested whether each character had a visible drawing before composing the page. This rejected 229 passages. In 227 the only obstacles were whitespace characters. The remaining two also contained other unsupported marks.

We kept the earlier training exclusions, the checks for shared passages and questions and the requirement of two questions with disjoint answer locations. We also excluded the earlier panel. Of the 227 newly printable passages, 226 distinct eligible passages remained. Each received two typed questions in order. The layouts use the same wording. The original layout respects newlines and advances tabs to the next four-space stop. Reflow treats each whitespace character as one space. Every reflowed picture reproduced the earlier printing algorithm exactly. The reader sees a generated picture of the published text. The publisher did not supply the page layout.

## Two fonts that imitate handwriting

| Camera | Original, exact | Both | Reflow, exact | Both | F1 | Reflow F1 | Edits | Reflow edits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hands | 148/904 | 16/452 | 148/904 | 16/452 | 33.80 | 33.88 | 22.91 | 22.91 |
| Repeat | 161/904 | 19/452 | 161/904 | 19/452 | 35.20 | 35.15 | 21.87 | 21.87 |
| Cover | 148/904 | 19/452 | 148/904 | 19/452 | 32.27 | 32.27 | 25.01 | 25.00 |
| Row | 168/904 | 19/452 | 169/904 | 20/452 | 34.12 | 34.31 | 24.46 | 24.47 |
| Cross | 167/904 | 20/452 | 166/904 | 20/452 | 36.10 | 36.04 | 20.88 | 20.87 |

The writing panel keeps UKai and Long Cang together. Exact counts individual replies. Both requires two correct replies on a single picture. Character F1 and mean edit rate use a scale of 100. Missing replies count as errors. Each camera shares the same trained answer network.

With Hands, preserving the original breaks and reflowing the story each gave 148 exact answers in 904 attempts. The raw edit counts differ by three, 17,457 against 17,454 over 76,770 marks. Two right answers on the same picture remained rare. With Cross both were right on 20 of 452 pictures.

## Noto Sans CJK

| Camera | Original, exact | Both | Reflow, exact | Both | F1 | Reflow F1 | Edits | Reflow edits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hands | 170/452 | 35/226 | 170/452 | 35/226 | 53.64 | 53.64 | 0.78 | 0.78 |
| Repeat | 169/452 | 36/226 | 170/452 | 37/226 | 53.42 | 53.64 | 1.20 | 1.20 |
| Cover | 169/452 | 35/226 | 169/452 | 35/226 | 53.52 | 53.52 | 0.76 | 0.76 |
| Row | 170/452 | 36/226 | 170/452 | 36/226 | 53.66 | 53.66 | 0.86 | 0.86 |
| Cross | 169/452 | 35/226 | 170/452 | 36/226 | 53.48 | 53.70 | 0.86 | 0.86 |

Hands got both answers right on 35 of 226 pictures in print. Its mean edits fell below one per 100 signs. Even a typed passage only let this answer network get both questions right 38 times.

## Did the difference survive a change of layout?

| Panel | Comparison | Exact gain | Both gain | Edit reduction |
|---|---|---:|---:|---:|
| Writing | Hands versus Hands, reflow | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [-0.02, 0.02] |
| Print | Hands versus Hands, reflow | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Writing | Hands versus Hands, shifted | 16.26 [13.72, 19.03] | 3.54 [1.99, 5.31] | 0.00 [-0.63, 0.61] |
| Print | Hands versus Hands, shifted | 37.39 [32.96, 42.04] | 15.49 [11.06, 20.35] | 0.00 [-0.40, 0.40] |
| Writing | Cross versus Row | -0.11 [-2.10, 1.77] | 0.22 [-1.33, 1.77] | 3.58 [3.31, 3.85] |
| Print | Cross versus Row | -0.22 [-1.11, 0.44] | -0.44 [-1.33, 0.00] | 0.00 [-0.05, 0.05] |
| Writing | Cross versus Cover | 2.10 [0.11, 4.09] | 0.22 [-1.33, 1.77] | 4.13 [3.84, 4.41] |
| Print | Cross versus Cover | 0.00 [-0.66, 0.66] | 0.00 [0.00, 0.00] | -0.10 [-0.15, -0.05] |
| Writing | Cover versus Repeat | -1.44 [-3.43, 0.44] | 0.00 [-1.77, 1.77] | -3.14 [-3.44, -2.86] |
| Print | Cover versus Repeat | 0.00 [-0.66, 0.66] | -0.44 [-1.33, 0.00] | 0.44 [-0.03, 1.33] |
| Writing | Type versus Hands | 22.12 [18.81, 25.66] | 13.27 [9.29, 17.70] | 22.91 [22.50, 23.35] |
| Print | Type versus Hands | 0.88 [-0.44, 2.21] | 1.33 [-0.88, 3.54] | 0.78 [0.53, 1.07] |

All differences in points with unadjusted 95% percentile intervals, resampling whole passages 10,000 times. Positive favours the first method. Type is the same text input for both panels. Shifted keeps the questions and shows the next passage. Transcription in this condition is scored against the text actually shown.

Cross reduced transcription errors by 3.58 per 100 signs against Row on the two writing faces. It gave 167 exact answers to Row’s 168. Against Cover, Cross gained 19 exact answers. The interval for this latter difference just excluded zero.

The type input alone gave 174/452 exact answers. With a different passage, Hands gave 1/904 in the writing panel and 1/452 on ordinary print.

Keep the original camera. The comparison with Row again fails the requirement of an advantage on both reading and answering. The printer fix did let us study 226 more passages without changing any weights. The two writing faces approximate handwriting. These results do not measure human penmanship.

## Scope

The camera weights were fixed before inspecting these results. [One GPU run](read.json) produced 7,684 sessions. We verified all returned glyph files before joining the stored references and independently checked 15,368 answer records including omissions. The 34 sessions per passage reuse elements and questions. These results concern the screened subset and the fixed weights. The source excludes the earlier 71 and the two passages with additional printing failures. Prior exposure of pretrained components remains uncertain.
