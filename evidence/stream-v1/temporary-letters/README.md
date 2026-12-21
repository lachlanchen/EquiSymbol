# Giving unfamiliar drawings a temporary name

[Design](protocol.md) · [Estimator and proof](method.md) · [Decisions](result.json) · [Independent check](recount.json) · [Use the reader](usage.md)

On 338 multilingual pages containing four unfamiliar drawings, a reader using two temporary alphabets gave **four correct drawings on 239 pages** when questions arrived as text. When it had to read those questions in pictures, it passed **209 pages**. The previous smaller Predict reader passed 181. Its architecture, number of parameters and treatment of questions all differ. Only the Single, Cycle and All comparison holds the backbone fixed.

The second reading added 13 pages over Single for typed questions (3.85 percentage points, 95% interval 0.30 to 7.37). With the printed questions it added eight (2.37 points, −0.89 to 5.59). The printed result also falls short of the 70% target and its comparison with All extends below the five-point margin. All three criteria required both paths, so the method remains experimental.

The change of question format deserves attention. The printed Cycle result for English was 94/128 against 93 typed. For Chinese it was 53/82 against 66, for Spanish 34/64 against 41, and for German 28/64 against 39. This comparison describes these renderings. Changing presentation can also change the computation the model uses to relate a question to its page.

On two illustrated shipping records we asked which drawing marked dispatch and which marked arrival. The reader had to follow the drawings after they moved. Both typed and printed questions returned all 16 requested cuts in English and Chinese. The [worked examples](../reading-desk/) use authored documents. They are separate from the larger comparison below.

[![Dispatch and arrival in the English record](../reading-desk/examples/parcel-en-0.png)](../reading-desk/examples/parcel-en-0.png)

To ask for a drawing without spelling it, the reader locates occurrences on a page. On a second copy it covers the detected rectangles with temporary letters. The first assignment puts A at the first location, B at the second and so on. A second assignment moves each letter one place. By comparing the scores for **the same letter** on the two versions, the reader can remove a fixed preference for that letter. It solves for the scores around the ring and sends back the original cut as a glyph. The inserted letters never replace the source in the saved answer.

Changing assignments helps separate a name preference from the location a question refers to. A preference for a particular location or a failure to understand the question can survive intact. The [derivation](method.md) includes the error bound and the exact assumptions behind this calculation.

## The unit is a whole page

Ask two questions, exchange the drawings associated with the answers, and ask again. Count a success only if **all four** requests recover the right location and the original pixels and stop. Cuts is the ceiling imposed by detection. Predict and Transfer are earlier policies with a smaller language backbone, kept in their one original presentation. The newer policies use the same 8B reader for a single temporary alphabet, a cycle of two assignments or all rotations. Other question gives each reply from Cycle to the opposite question.

Marks | Question | Pages | Groups | Cuts | Predict | Transfer | Single | Cycle | All | Other question
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
Two | Typed | 256 | 128 | 244 | 143 | 156 | 181 | 194 | 194 | 6
Two | Printed | 256 | 128 | 244 | 143 | 156 | 151 | 166 | 166 | 3
Four | Typed | 338 | 307 | 334 | 181 | 149 | 226 | 239 | 235 | 0
Four | Printed | 338 | 307 | 334 | 181 | 149 | 201 | 209 | 217 | 0

The two-mark set has historical forms in 128 English and Chinese paragraphs, each printed twice. The four-mark set uses drawings from Kuzushiji-49 in 338 edited paragraphs from the previous MLQA test selection. The original answer spans determined where to insert the drawings. Replacing them can make a question ambiguous or impossible. We reused an existing study population and retained errors and missing proposals. These measurements describe binding in edited text. They do not measure general reading of the historical script or performance on a fresh benchmark.

## How much did a second view contribute?

Marks | Question | Cycle minus | Points and 95% interval | Gains | Losses
---|---:|---:|---:|---:|---:
Two | Typed | Predict | 19.92 [12.11, 27.73] | 63 | 12
Two | Typed | Transfer | 14.84 [6.64, 23.05] | 55 | 17
Two | Typed | Single | 5.08 [-0.39, 10.94] | 23 | 10
Two | Typed | All | 0.00 [0.00, 0.00] | 0 | 0
Two | Typed | Other question | 73.44 [65.23, 81.25] | 194 | 6
Two | Printed | Predict | 8.98 [0.78, 17.19] | 51 | 28
Two | Printed | Transfer | 3.91 [-4.30, 12.11] | 40 | 30
Two | Printed | Single | 5.86 [-1.17, 12.89] | 37 | 22
Two | Printed | All | 0.00 [0.00, 0.00] | 0 | 0
Two | Printed | Other question | 63.67 [55.47, 71.48] | 166 | 3
Four | Typed | Predict | 17.16 [10.64, 23.65] | 95 | 37
Four | Typed | Transfer | 26.63 [20.06, 33.04] | 119 | 29
Four | Typed | Single | 3.85 [0.30, 7.37] | 25 | 12
Four | Typed | All | 1.18 [-1.81, 4.40] | 17 | 13
Four | Typed | Other question | 70.71 [65.78, 75.52] | 239 | 0
Four | Printed | Predict | 8.28 [1.80, 14.62] | 75 | 47
Four | Printed | Transfer | 17.75 [11.54, 23.89] | 94 | 34
Four | Printed | Single | 2.37 [-0.89, 5.59] | 21 | 13
Four | Printed | All | -2.37 [-6.31, 1.48] | 19 | 27
Four | Printed | Other question | 61.83 [56.61, 67.06] | 209 | 0

We resampled paragraphs on the two-mark set and articles on the four-mark set. Translations stay together. Each of 10,000 draws retains all the prints of each sampled group. The intervals are the 2.5 and 97.5 percentiles, in percentage points. Gains and losses count prints.

Question | Quote criterion | Gain over one | Within five points of all
---|---:|---:|---:
Printed | No | No | No
Typed | Yes | Yes | Yes

The [three predeclared checks](protocol.md) refer to four marks. The first requires at least 70% complete and positive lower limits over both earlier readers and the reassignment control. The second requires the lower limit against Single to exceed zero. The last requires the lower limit against All to exceed −5 points. Each claim requires both question presentations.

Marks | Language | Pages | Typed single | Typed cycle | Typed all | Printed single | Printed cycle | Printed all
---|---:|---:|---:|---:|---:|---:|---:|---:
Two | en | 128 | 108 | 109 | 109 | 94 | 100 | 100
Two | zh | 128 | 73 | 85 | 85 | 57 | 66 | 66
Four | de | 64 | 36 | 39 | 34 | 29 | 28 | 30
Four | en | 128 | 89 | 93 | 92 | 91 | 94 | 94
Four | es | 64 | 36 | 41 | 43 | 31 | 34 | 39
Four | zh | 82 | 65 | 66 | 66 | 50 | 53 | 54

## What can fail?

Marks | Question | Right | Other answer | Distractor | Other cut | Absent | Tied | Repeated site
---|---:|---:|---:|---:|---:|---:|---:|---:
Two | Typed | 884 | 117 | 0 | 23 | 0 | 8 | 94
Two | Printed | 837 | 165 | 0 | 22 | 0 | 13 | 156
Four | Typed | 1141 | 57 | 154 | 0 | 0 | 0 | 58
Four | Printed | 1078 | 94 | 180 | 0 | 0 | 7 | 98

The first five counts divide all four requests per print for Cycle. Tied counts multiple maximizing addresses before the tie is resolved in reading order. Repeated site counts pairs of different questions that received the same location on one version of the page.

Marks | Question | Exact cuts | Same copies | Same site in both views | Different from All | Later reads | Mean residual
---|---:|---:|---:|---:|---:|---:|---:
Two | Typed | 244 | 238 | 853/1024 | 0 | 0 | —
Two | Printed | 244 | 238 | 694/1024 | 0 | 0 | —
Four | Typed | 329 | 313 | 1155/1352 | 85 | 1352 | 1.8770
Four | Printed | 329 | 313 | 1087/1352 | 135 | 1352 | 2.1396

Exact cuts and unchanged copies after lettering count prints. Same site compares the two separate uncorrected choices, mapped back to positions, on requests with at least two sites. Different from All counts how often Cycle and All returned different sites in these requests. We used the first two readings to predict the later observations, removed the mean offset and measured the root mean squared error in logit units. Additivity would give zero residual.

## Cost of one question

Question | Assignments | Timed | Median ms | Total seconds
---|---:|---:|---:|---:
Typed | single | 32 | 440.6 | 14.31
Typed | cycle | 32 | 819.3 | 26.03
Typed | all | 32 | 1480.2 | 47.52
Printed | single | 32 | 523.9 | 16.75
Printed | cycle | 32 | 957.6 | 30.38
Printed | all | 32 | 1774.6 | 56.33

The first 32 four-mark prints supply one uncached question per presentation and budget, cycling the order. Time starts with the decoded image and includes the detector, question preparation, scoring and packaging. The separate bulk pass can share lettered pages across questions. It measured 4,752 requests and 14,840 letter-score vectors. Every question rendered. An independent calculation checked 19,008 returns including the reassignment control, and 80 intervals.

The pass and separate clock trials lasted 2,619 seconds on one RTX 4090 D, including 12.20 seconds to load the shared model. Peak allocation was 16.85 GiB. The cumulative whole-board counter advanced 721 kJ, including 668 kJ between the start and end of bulk reading. These measurements exclude the CPU's energy. On printed questions, Cycle took 0.958 seconds at the median, between 0.524 for Single and 1.775 for All.

See the [earlier study](../ink-in-context/) for source selection and credits, and the [record of timings](emit.json) and [numerical replay](seal.json) for the original measurements. Source passages, their inserted drawings, questions and item-level answers remain private.
