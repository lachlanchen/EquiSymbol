# Reading a question for signs of missing evidence

A possible quotation can have a high probability simply because it is the most plausible phrase on the page. On 416 unanswerable questions about the supplied passages, the visual reader's own probability let through 151 answers. The new Local check let through six. Its cost was a low rate of acceptance on ordinary questions. [The decision](result.json) leaves automatic approval off.

## Training

Keep all 32,165,390 parameters of [the visual reader](../screen-energy/) fixed. Attach one trainable detector to its last block before the reply. On a group of question marks, compare its state with a global state and the state containing the predicted answer start. Give the group a log score for absence. Local averages the **exponentiated** scores over the question, weighted by the number of marks, then takes the log. Average takes the weighted arithmetic mean of the log scores. The [derivation](theory.md) explains how one high score can receive greater influence. It does not identify a logical flaw in the question.

Each detector has 74,849 parameters. Both used the same initial values, training order and four passes over 35,209 training examples from 8,695 passage groups. Training losses by pass were 0.4083, 0.3787, 0.3671, 0.3599 for Local and 0.4078, 0.3793, 0.3701, 0.3631 for Average. A separate 8,725 examples from 2,108 groups gave 8,386 quotations and 2,001 exact location hits for logistic calibration. Strength uses the reader's action odds and lengths alone. Local and Average each add their own absence log score to these features. Peak uses the original probability without fitting a calibration. These estimates concern the same answers in each comparison.

## Two ways to go wrong

The evaluation used new question and passage identifiers screened against earlier panels and the supervised training inventory. The same reader and upstream data sources have been studied before. For each of 96 Wikipedia and 96 Reddit paragraphs in SQuADShifts, we asked two questions in two layouts and one on a substituted page. We also took one answerable and one unanswerable question from each of 416 other SQuAD 2.0 development passages across 35 article titles. The article topic is therefore useful for identifying the page but insufficient to distinguish the pair. Two ordinary calls had unavailable pictures. They count as review.

|Accepted / unsupported among them|Intact, 768|Substitution, 192|Answerable, 416|No answer, 416|
|---|---:|---:|---:|---:|
|All quotations|746 / 238|76 / 76|414 / 100|400 / 400|
|Peak|317 / 30|4 / 4|204 / 17|151 / 151|
|Strength|0 / 0|0 / 0|0 / 0|0 / 0|
|Average|95 / 6|0 / 0|69 / 8|9 / 9|
|Local|115 / 13|0 / 0|72 / 9|6 / 6|

A supported answer must match the normalized reference text and quote its location with at least 80% precision and recall on nonwhite marks against that same reference. An answer on a substituted page or an unanswerable question never qualifies. The score assigns one unit to a supported acceptance, subtracts three for an unsupported one and assigns zero for a requested review. The assumed costs put the threshold strictly above 0.75 probability. They are not measured user costs.

## Decision

On all 960 ordinary and substituted calls, Local earned 6.56 units per 100 calls above universal review (paired 95% interval 2.60 to 10.21). Peak earned 19.27. On the 832 same-topic calls Local earned 2.16 per 100 (−0.73 to 4.93) and Peak earned −38.10. The Local advantage over Average on these same-topic calls was 0.96 (−0.37 to 2.38). Both intervals for that comparison include zero. We resampled whole paragraphs by source for the first study and whole article titles in the second.

Local accepted 14.97% of the 768 intact calls, one acceptance below the 15% minimum. Even with that extra acceptance the lower limit on same-topic value against review would still fail. The selection rule and the cutoff remain unchanged. A calibrated probability of support learned from an absence-heavy sample cannot be assumed to transfer to a different question mix.

## Resources and verification

The single RTX 4090 D run used one CPU and no process swap. Feature extraction, both fits and calibration took 28.21 s. The evaluation process took 138.83 s including restoration, all calls and records. The GPU board counter increased by 12.13 kJ during its measured interval, excluding host energy. An independent reduction of all 1,792 calls reproduced the ten intervals to within 3.34 × 10⁻¹⁶. This is a computational check of a single comparison.

[Protocol and sources](protocol.md) · [selection](source.json) · [pictures](render.json) · [learning](fit.json) · [predictions](read.json) · [ink check](seal.json) · [scores](result.json) · [recount](check.json) · [kernel](kernel.json)
