# Answering once while preserving a deliberately repeated picture

On 64 further pages of two histories of Chinese writing, a change in decoding alone improved exact responses to new questions from **1,139 to 1,319 of 1,536**. There were 180 gains and no losses. CTC frames had previously turned one request for a column into two copies. In [the new probability law](likelihood.md), a sequence of whole-column events denotes just one column. Two mentions of one individual form may still give two copies. The reader chooses addresses in an anonymous bank of original crops. It has no table of questions, answers or script names.

### The wording mattered

| Optical weights and decoder | Named / 1,280 | Whole / 256 | All / 1,536 | Reused wording / 1,280 |
|---|---:|---:|---:|---:|
| Original weights, frame decisions | 1,021 | 118 | 1,139 | 1,068 |
| Original, group the winning frame path | 1,169 | 150 | 1,319 | 1,159 |
| Original, select reply type then decode | 1,169 | 150 | 1,319 | 1,154 |
| Original, maximize full answer mass | 1,169 | 150 | 1,319 | 1,159 |
| Retrained, maximize full answer mass | 1,093 | 149 | 1,242 | 1,180 |
| Smaller retrained model | 1,088 | 135 | 1,223 | 1,148 |
| Retrained, ordinal prior replacing captions | 1,022 | 149 | 1,171 | 1,093 |
| Retrained, shifted captions | 113 | 149 | 262 | 239 |

With new questions the original weights gained 11.72 percentage points (95% interval 9.70 to 13.74) when the decoder changed. Grouping the best path produced identical replies to full search in this condition. Full search can give a different answer on [explicit counterexamples](../../../tests/test_stream_answers.py). Its numerical cost buys probabilities and a bound on the best remaining answer. No empirical gain over grouping was established here.

The preregistered primary comparison retrained the same 55,262 parameters and changed the decoder. It gained 6.71 points (5.66 to 7.75) over the original frame method. It passed the [criteria](plan.md), with 197 gains and 94 losses. The improvement for whole columns was 12.11 points (8.98 to 15.23). On the 1,280 named questions the gain against the ordinal control was 5.55 points (0.78 to 11.17), and against shifted captions 76.56 points (73.67 to 79.22). It rejected 112 of 140 requests for unavailable forms. There was no change on reversing intact key and address pairs. The smaller variant, 27,630 parameters, had a difference of −1.24 points (−3.52 to 1.17) against this fit, missing the two-point lower limit.

Against the **stronger decoding-only comparison**, retraining lost 5.01 points (−7.16 to −2.93) with new wording but gained 1.64 points (0.31 to 2.97) with the old question bank on these same pages. The full reader is the selected fit under the original rule. The earlier weights under the new decoder remain an important alternative. An identifiable issue is that ordinary named replies cannot distinguish mass assigned to the two null-like frame events. Reported intervals resample pages within each book 10,000 times. The questions are fixed across resamples. A change of phrasing is an additional source of uncertainty.

### What remains difficult

The original decoder returned the entire column twice on 32 of 256 new whole-column requests. Both grouped readers eliminated these duplicate-column errors. Both also returned nothing on 96 requests for a column. Among the 74 new questions whose answers require an explicit repeated drawing, all three readers got 62 completely right. An order-sensitive test used the original source index for every repeated item. Matching required a different detected box for each distinct reference and intersection over union of at least 0.50.

The automatic camera read 107 of 112 newly worded printed lines correctly. With the actual cut question pixels the scores were 1,095 (original frame method) and 1,237 (retrained full), out of 1,536. Re-rendering the camera's estimated characters gave 1,139 and 1,234. These are controlled printed lines in two typefaces. The scans of the answering pages were genuine unmarked book pages.

### Material and checks

The [source selection](sources.json) kept 32 scans per book after earlier experiments and exact image matches were excluded. A correction to the drawing overlay left the [initial roster](enrollment.json) byte-identical. A model reviewed the 452 boxes and printed labels, removing one parenthetical note before training. There was no separate human adjudication. Prior OCR training contained 23 text lines on 20 pages. The other 44 pages still belong to these two editions. Neither the [112 new phrasings](../../../research/stream_whole_questions.py) nor the 90 earlier ones occurred as a whole training or development request, including case and whitespace folding. The test uses shared terminology. It measures ordered selection of real drawings in a known layout.

The previous [training schedule](../pointer/schedule.json) supplied identical exposures, order and input augmentation. Fitting both networks on one core took 277.1 seconds. The two heads tied at 868/1,024 on development questions using reference positions. The same camera and book extension cost 7,105,848 fitted numbers. The [response evidence](freeze.json) includes 19 conditions and both question populations, with the same 64 page reads. Median camera and binding time was 535 ms. Selection and transfer took a further median 2.29 ms for the primary reader on new typed questions, excluding the reusable question encoder. No language decoder ran.

All 53,504 frame paths agreed with the direct score check. Every search completed within budget. For the primary reader the largest search on new questions used five expansions and the smallest computed margin was 0.00978. Scoring verified the 448 distinct detected crops used in the banks and reconstructed all 98,998 returned cells, including those in incorrect answers. An independent geometric [recount](replay.json) reproduced the complete-response counts from the original locations, raw indices and unmodified questions. The scans, fitted visual components and response pixels stay private.

[Enrollment](roster.json) · [Training](fit.json) · [All metrics and contrasts](result.json) · [Formal analysis](likelihood.md) · [Code](../../../radial/stream_answers.py) · [Replay program](../../../research/check_stream_whole.py)
