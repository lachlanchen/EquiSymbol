# A shorter quotation can still miss the answer

On the 650 Chinese questions in [the original visual reading study](../questions/), 331 responses included a whole correct answer. Of those, 263 also included extraneous material. This prompted a test of whether the reader already had enough information in its interval scores to fix the boundaries.

We [fixed the comparison](protocol.md) after inspecting those original totals. We reused the first 344 mixed-print questions in the smaller panel (192 English and 152 Chinese) to fit two small corrections. We then kept each coefficient fixed for a second collection of 903 questions from different articles. The first comparison is exploratory. The second tests the correction prospectively.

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

## Applying the frozen coefficients to 903 other articles

Each question has a different article. The [additional study](../glance/comparison.md) used mixed print. None of the 903 examples shared a screened article, question or passage with the calibration group. A further 300 articles remained reserved. The four-coefficient rule uses probability and length. The ten-coefficient rule also uses the endpoints and both containment sums.

| Reader | Language | Questions | Exact, original | Four | Ten | Ten minus original, paired 95% interval (percentage points) | Loss, original → ten (nats) |
|---|---|---:|---:|---:|---:|---:|---:|
| Full page | Chinese | 529 | 49 | 40 | 43 | −2.6 to +0.2 | 13.49 → 6.91 |
| Full page | English | 374 | 196 | 199 | 196 | −0.8 to +0.8 | 5.07 → 2.70 |
| Shifted | Chinese | 529 | 14 | 16 | 16 | −0.8 to +1.5 | 22.86 → 7.76 |
| Shifted | English | 374 | 109 | 108 | 111 | −0.8 to +1.9 | 4.14 → 3.49 |

For the full reader in Chinese the median reply shrank from twelve glyphs to three. Complete answers with surplus text fell from 167 to 95. Where did the other 72 go? A [recount of the two endpoints](contacts.json) gives three exact replies, 17 fragments inside the answer and 52 intervals entirely outside every accepted answer. The four new exact replies came at the cost of ten earlier successes. Even an oracle choosing among the three outputs after seeing the references could get only 53 of 529 correct. For the shifted reader the corresponding limit was 20 of 529. These limits apply only to the three recorded choices. They leave open what a reader that scores different intervals could do.

The paired comparison sampled articles 10,000 times. Both readers missed the required positive lower limit for Chinese. In English the full reader also fell short of the one-point tolerance against the simpler correction (lower limit −1.9 points). On the shifted reader, erasing the question left 5/529 Chinese answers exact with or without the larger correction. The untouched control and the erase test matter. For the reader trained without page pretraining, the apparent Chinese gain from 16 to 23 also appeared with the question erased, from 2 to 10. No deployed answer changes.

The median extra selection step from a stored matrix took 0.80 ms per Chinese case and 1.77 ms per English case for the full reader, 0.83 and 1.78 ms for the shifted reader. The complete assessment took 55.8 seconds on one CPU core. The [independent recount](../../../../research/verify_extent_contacts.py) checks 30,168 endpoint pairs and 78 intervals across both studies. It includes the other readers, all erased questions and the separately reported calibration and combined groups. It uses the stored scores and coordinates.

[Additional results](additional.json) · [Original and corrected coordinates](additional.jsonl.gz) · [All transitions](contacts.json)

