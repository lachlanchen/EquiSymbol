# A shorter quotation can still miss the answer

On the 650 Chinese questions in [the original visual reading study](../questions/), 331 responses included a whole correct answer. Of those, 263 also included extraneous material. This prompted a test of whether the reader already had enough information in its interval scores to fix the boundaries.

We [fixed the comparison](protocol.md) after inspecting those original totals. We reused the first 344 mixed-print questions in the smaller panel (192 English and 152 Chinese) to fit two small corrections. A later article split is reserved for the prospective test. These exploratory results cover previously assessed questions.

## Applying the correction to the other 682 questions

| Language | Correction | Exact | Includes too much | Median length | Mean loss (nats) |
|---|---|---:|---:|---:|---:|
| Chinese | None | 57/498 | 192 | 13 | 13.65 |
| | Four coefficients | 54/498 | 104 | 2 | 6.73 |
| | Ten coefficients | 56/498 | 118 | 4 | 6.46 |
| English | None | 103/184 | 22 | 11 | 4.76 |
| | Four coefficients | 103/184 | 21 | 11 | 2.56 |
| | Ten coefficients | 103/184 | 21 | 11 | 2.48 |

Loss is the negative log of the summed probability at all valid answer positions, averaged over questions. A complete answer must match both boundaries. The larger correction gained seven exact answers and lost eight in Chinese (paired 95% interval for the difference, −1.8 to +1.4 percentage points). In English it gained one and lost one (−1.6 to +1.6). An appreciable improvement in probability assigned to the published answers did little for the best individual choice. The original reader remains unchanged.

## Two scans of the answer probabilities

For each interval of one to 96 glyphs the base network already assigns a probability. A correct phrase can have strong neighbours that occupy more or less space on the page. The [larger correction](../../../../radial/stream_extent.py) uses the log probability of the interval, the log of its length, the mean log probability of its two endpoints and the log total probabilities of spans covering it and spans within it. The smaller one uses only the first two. Each coefficient interpolates between two values according to the frequency of blank cells. No language tag enters the correction.

Write $P(i,j)$ for the mass of an interval with inclusive endpoints. The mass of intervals covering it is the sum of $P(i,t)$ over $t\\geq j$ plus the mass covering $[i-1,j]$. Intervals inside it contribute the sum of $P(i,t)$ over $t\\leq j$ plus the mass inside $[i+1,j]$. Treat an invalid interval as having zero mass. The two partitions are by starting point. Row prefix and suffix sums followed by sweeps over widths compute both arrays in time and space proportional to the number of band entries. All additions involve nonnegative values.

The [fit](fit.json) used 13,010,820 legal locations and one CPU core. The infinity norm of either regularized gradient was below 0.000001. The larger correction took a median 1.54 ms per Chinese question in the separate group, counting from a stored score matrix through selection. This excludes the page encoder, image preparation and display.

[Original and adjusted results](reused.json) · [Per-question scores and image digests](reused.jsonl.gz) · [Optimizer](../../../../research/fit_stream_extent.py) · [Assessment](../../../../research/assess_stream_extent.py)
