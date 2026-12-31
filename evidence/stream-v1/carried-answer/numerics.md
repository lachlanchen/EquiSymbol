# Which normalization failed?

One update sequence ended at the prescribed 15,824th step. It wrote the [final weights and losses](training-stop.json), reloaded those weights, checked their tensor signature and stopped while summing quotation probabilities on a training page. One of six windows had an absolute deviation of 0.0000229435. The existing limit was 0.00002. The log contains 43 points through the last step. The stop preceded any development run. The training service recorded 530.4 CPU seconds and 2,209,665,024 bytes peak host memory. The original board energy and peak allocation were lost at the stop. The restore service has its own measurements.

## Check before reading new material

Keep the original fit, thresholds, masks and raw probabilities. Rebuild the six training collections and scheduled order, compare each batch to the saved address sequence and verify every log point from the step ledger. Reload the terminal parameters twice and compare every output tensor bit for bit on the original twelve probes, the first and widest examples of each collection. Require the printed sequence of normalization errors through the failure to match exactly.

For each window save the digest of the actual input to log softmax. The ordinary CPU call on that input must reproduce every original log probability. Record every failure of the original test. Recompute only log softmax in double precision from that same tensor. Require the original support checks and best address to agree and the double sum to be within $10^{-11}$ of one. Independently sum the elementwise differences of the two probability arrays and subtract that sum from the original mass. The remainder must also agree with one within $10^{-11}$. Stop if a limit fails. This isolates the effect of precision on that operation. The reader continues to use its original log probabilities everywhere, including in its learned refusal decision. No new updates, altered answers or model selection.

The [restore code](../../../research/carried_answer/restore.py) and [negative controls](../../../tests/test_carry_precision.py) follow the diagnostic used for the [earlier reader](../retained-actions/roundoff.md).
