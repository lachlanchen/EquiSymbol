# What is lost when the two coordinates are independent?

Forcing the two output coordinates to be independent changed **78 of 768 readings**, yet left the count of exact transcriptions at 385. Every change occurred on a line that both methods got wrong. The probability assigned to the true sequence did change. It cost 23.45 extra bits per line on average to specify these same references. The two results concern different properties of a reader.

[Design](protocol.md) · [Margin calculation](derivation.md) · [Lean record](kernel.json) · [Measurement](result.json) · [Model experiment](../paired-type/)

## One fitted model, two laws

We restored the larger Table model from the [camera comparison](../paired-type/). At each frame the camera first assigns probability to the 128 × 64 grid. We kept this amount and both marginal distributions but replaced the joint distribution in the grid by their product. The outside addresses, including blank, were unchanged. The product still requires the entire table in this experiment. Separately, Pair learned two compact outputs from the start.

| Source | Table exact | Product exact | Pair exact | Different strings | Table bits | Product bits |
|---|---:|---:|---:|---:|---:|---:|
| Passages, familiar type | 192 | 192 | 191 | 0 | 0.01 | 0.01 |
| Passages, UKai | 2 | 2 | 0 | 15 | 68.18 | 103.72 |
| Shuffled, familiar type | 191 | 191 | 186 | 0 | 0.04 | 0.07 |
| Shuffled, UKai | 0 | 0 | 0 | 63 | 92.81 | 151.05 |
| All strips | 385 | 385 | 377 | 78 | 40.26 | 63.71 |

Each group contains 192 strips of 24 signs. The ordinary groups differ in both passage and type. The last two columns compare mean costs of the actual complete line, summing all possible CTC paths for it. Each law was normalized in binary64. An independent recurrence agreed within 1.14 × 10⁻¹³ bits. All 147,456 original frame winners matched the archive.

From full to product, the number of edits on ordinary passages stayed at 1,427 in UKai, despite changed transcriptions on 15 lines. It rose from 2,252 to 2,263 on shuffled UKai lines. Pair made 2,233 and 3,660 edits respectively. Multiplying Table's own marginals after training did not reproduce the larger error of a model trained with separate heads. The result leaves representation learning and optimization as possible contributors.

## Which decisions cannot move?

Mass leaving a cell has to be replaced in both its row and its column. The [calculation](derivation.md) bounds how much this can change the gap between two competing addresses. It certifies a particular frame decision if the margin is large enough. We checked the inequalities with a numerical cushion of 10⁻¹⁰ and compared every certificate against the observed winner.

| Bound | Frames of 147,456 | Entire lines of 768 |
|---|---:|---:|
| Probability of entering the grid alone | 130,206 | 1 |
| Ignoring the two conserved marginals | 144,097 | 389 |
| Using both marginals | 145,235 | 394 |

The last bound covered another 1,138 frames and five whole lines. None of the certified decisions changed. Of 2,221 uncovered frames, 95 changed and 2,126 held. The changes touched 80 paths. Two paths still collapsed to the same output string. A stable frame winner can be wrong. The bounds concern stability under this projection alone.
