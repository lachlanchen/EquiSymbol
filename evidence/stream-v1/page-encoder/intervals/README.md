# When the inside of an answer helps locate its ends

Teach and Vote start from the same compact visual reader. Both learn from the inside of a correct answer as well as its endpoints. For each cell, a projection learns how likely the cell is to belong to the answer and how far each boundary lies. **Teach** discards the projection after training. **Vote** keeps it and uses the geometric mean of support over a proposed interval to change the score at inference. **Off** disables that last operation after Vote has learned to rely on it. [Design](protocol.md) · [Calculation](derivation.md) · [Training inputs](../glance/parallel/inputs.md)

## What the original comparison can establish

The original Baidu DuReader Robust record had one empty document title for the entire development set. The [document rule](sources.md) admits just one component, far below the required 200. **The primary result does not qualify.** We report the [additional paragraph analysis and bilingual controls](additional.md) separately. Of 1,369 eligible paragraphs, 290 passed the additional overlap screen. The rest are included in the full count. Among the 290, switching from Teach to Vote gains three correct answers and loses seven. Its interval for the difference is −3.45 to +0.69 percentage points.

| Exact pictured interval | Questions | Vote | Off | Teach | Together | Start | Pages |
|---|---:|---:|---:|---:|---:|---:|---:|
| DuReader paragraphs | 1,369 |136|33|145|144|38|105|
| Screened subset |290|23|10|27|27|6|23|
| XQuAD, English |850|306|135|310|297|285|445|
| XQuAD, Chinese |1,180|223|41|211|227|85|230|
| MLQA, English |374|126|66|125|122|109|196|
| MLQA, Chinese |529|32|5|36|29|14|49|

[Start](../glance/) is the 381,666-parameter shifted reader. [Together](../glance/parallel/) continues it with paired Chinese prints, without the interior signal. [Pages](../questions/) has 40,566,178 parameters and different training. The additional visual projection costs 12,545 parameters. The two new fits used 14,830 steps each on one RTX 4090 D and took [284 seconds](teach.json) and [289 seconds](vote.json). The reading panels overlap earlier evaluations.

## What a close total conceals

On 1,180 eligible Chinese XQuAD questions, Together scores 227 against 230 for Pages. The paired article interval for Together minus Pages is −2.96 to +2.45 points, with 135 gains and 138 losses. The count is close, but the mean intersection over union of the predicted and accepted intervals drops from 0.329 to 0.245. Pages returns a mean of 20.49 glyphs, versus 8.22 for Together. It includes the entire correct interval with excess material 439 times versus 92. Removing question ink and cross-field matching reduces Together's 227 to 30. The same comparison on English XQuAD has a gap of 148 answers against Together.

Only 850 questions have eligible prints in **both** languages. Start answers both correctly on 27, Together on 85, Teach on 80, Vote on 89 and Pages on 109. For two different questions about the same paragraph, with all acceptable intervals disjoint, Together answers both on 25 of 180 English pairs and 15 of 236 Chinese pairs. Pages gets 60 and 14. These diagnostics overlap earlier samples.

Vote minus Teach on Chinese XQuAD is 12 answers, with 47 gains and 35 losses, interval −0.34 to +2.31 points. Turning off the votes after training drops 223 correct selections to 41. A component can be essential to its own trained network while offering little gain over training without it. The original deployment remains unchanged.

## Timing a full request

The [clock](timing.md) starts with two streams of unlabelled cells and stops after copying the chosen original pictures. It includes the image measurements and device transfers. The 64 requests mix corpora and languages. Six timed full rounds rotate order. Each value below is the median round time divided by 64. This measures warm single-request service. Page segmentation and loading the weights are outside the measurement.

| Reader | Parameters used | [One CPU core](cpu.json), ms | [One GPU](cuda.json), ms |
|---|---:|---:|---:|
| Pages |40,566,178|453.237|18.033|
| Start |381,666|6.996|4.592|
| Together |381,666|7.588|4.735|
| Teach |381,666|6.807|4.523|
| Vote |394,211|7.726|5.006|
| Off |381,666|6.233|4.794|

The factor of 106.3 for model coefficients corresponds here to a factor of 59.7 for CPU latency and 3.81 for GPU latency between Pages and Together. Every model, including Off, reproduced its saved picture and location for all 512 calls on each device. The optional trained head remains on disk for Off. The comparison includes no CPU vector optimization specific to one reader.

All 51,624 [answers](freeze.json), including question erasures, and 1,487,228,220 legal interval scores passed an [independent source and image check](verification.json). The [full results](result.json) include the per-reader coverage statistics and paired intervals. The [independent count](statistics.json) reconstructs all 51,624 credits as sets of cells and all 393 interval estimates from resampled documents. It uses the local original files and releases only aggregate statistics. Each interval uses 10,000 draws and holds the weights fixed. This is an extractive reading comparison. It gives no score for writing a new sentence.
