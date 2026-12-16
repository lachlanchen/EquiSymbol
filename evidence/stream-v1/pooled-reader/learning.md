# Visual assignment and transfer

[Study design](protocol.md) · [Network](../../../equisymbol/pooled_reader.py) · [Training objective](../../../research/pooled_reader/learning.py) · [Alignment](alignment.json) · [Independent byte recount](recount.json)

A word may span several glyphs and a single glyph may require several pieces of a conventional language model. Assigning one token to each picture would distort both cases. The training index maps each picture to the causal prefix that first contains its final byte. A second calculation found all 53,646,087 endpoints by testing the leading bits of subsequent bytes and reconstructed every question and passage. The teacher's original pieces never have to be recovered from the student's prediction.

| Training source | Questions | Mark positions | Same endpoint as the preceding mark | Endpoint advanced by more than one piece |
|---|---:|---:|---:|---:|
| SQuAD | 57,820 | 39,421,419 | 30,859,332 | 317 |
| CMRC | 9,608 | 4,914,028 | 1,345,811 | 4,752 |
| DRCD | 20,538 | 9,310,640 | 1,816,405 | 137,043 |

Comparison restarts at each field. An endpoint advance of two can include a piece shared with another glyph. The piece count of 19,858,198 includes one intervening line break per question. The teacher uses the actual merges with Unicode normalization and special string recognition disabled. For each of the two selected layers we remove the state mean, normalize its variance, clip each entry to ±5 and normalize the vector to unit length. Each of 64 sign projections is rounded in units of 1/28 and clipped to the range of integers from −127 to 127. Sign seed 602889. The columns of the resulting sketch are centered separately within each field, counting marks with their multiplicities. Each remaining nonzero row is scaled to length one. Centered norms at most 0.001 in integer units have zero weight. The two fields each assign a total weight of one across the eligible marks, or zero if none remain.

## One map for sending and returning evidence

Site boundaries occur every four marks, counted from the start of the passage and backwards from the end of the question. For continuous reading count from the left. Each row of $W$ allocates a mark among its own and the two adjacent sites. Exclude sites across a field boundary and all empty sites. Reserve 1/32 for the home site. A softmax assigns the rest with logits given by a learned linear map of local ink and the following fixed offsets, in order from left to right.

| Phase | Previous | Home | Next |
|---:|---:|---:|---:|
|0|−0.5|0|−4|
|1|−2|0|−3|
|2|−3|0|−2|
|3|−4|0|−0.5|

The initial learned contribution is zero. All arms use the offsets alone in pretraining. The Fixed arm continues to do so. The other arms learn the change from local ink. Only after the shares are set do the eighteen position and repeat features enter the pool. For an occupied site $a$ the total weight $d_a$ is positive. The input to global attention uses $D^{-1} W^\top H$, with $D$ diagonal in $d_a$. The return uses $W$ on the transformed sites, followed by a gated addition to the original local states. A constant at all sites gives that constant at every live address. The local path preserves distinctions lost in the coarser signal.

The global reader applies two 128-wide transformer blocks four times. The first and fifth passes focus on question sites during paired reading. All eight use the full window during restoration. Before global attention the network reuses a 96-wide gated neighborhood operation at distances 1, 2 and 1. After attention it uses a second operation at 2 and 1. An interval decision uses two edge scores, a 32-dimensional interaction and a length score. The drawing output uses the transpose of the input projection, a learned background and a sigmoid. It rounds to eight bits before interpretation and uses a straight-through derivative while learning.

## Which prediction errors can change?

Let $v_i$ be the teacher target with weight $c_i$ and $z_a$ the unit prediction at a site. Predictions are normalized with a small denominator floor. The training cost before division by $C=\sum_i c_i$ is the expectation of $1-z_a^\top v_i$ under $c_i W_{ia}$. With $r_a=\sum_i c_i W_{ia}v_i$, this gives

$$
C-\sum_a z_a^\top r_a
=\left(C-\sum_a \|r_a\|\right)
+\sum_a\left(\|r_a\|-z_a^\top r_a\right).
$$

The first term is the least possible cost with these shares and unit predictions. It measures conflicting targets in the same site. A stronger predictor with the same shares can reduce only the second term. Both terms are recorded during supervised training. This statement concerns the auxiliary geometry. It gives no lower bound on the error of the final interval decision.

## Optimization fixed before training

Use random initialization, seed 602888, and restart the dropout stream at 602889 for every fit. Global gradient norm is capped at one. AdamW uses moments 0.9 and 0.95, weight decay 0.1 on matrices, 5% linear warmup and cosine decay to one tenth of the maximum rate. All question arms begin with the same terminal visual weights.

* The visual stage uses two microbatches of 64 windows per update, with peak rate 0.001. Each window has 144 occluded and 24 visible probe sites. Add the three-factor negative log likelihood of the drawing, 24 times its mean squared pixel error, one quarter of the loss on the clean glyph through the same eye and half the divergence from the original painter at temperature two, scaled by the squared temperature. Average over valid hidden sites and add 0.2 times the corresponding visible mean.
* During question training, use peak rate 0.00035 for visual layers and 0.0009 for grouping, geometry, decision layers and the disposable language predictor. Hide each four-mark passage block with probability one quarter on a random quarter of requests. Remove all repeat evidence on those requests. Add twice the squared Hellinger distance between paired span distributions and four times the mean semantic cost, omitting its gradient in Blocked. Once per eight updates add 0.45 times the visual loss on 32 training windows, without the painter. Revisit the same window addresses in every condition, with new masks. Report reused positions separately.

There are 382,551 learned inference weights including the tied image decoder and spelling reader. The optional camera for uncut pages adds 18,870. The two-layer semantic predictor has 65,920 training weights. Neither the language model nor its sketches are on the inference path. Report the complete storage, training and runtime costs separately. All material follows the [original training and exposure rules](../page-encoder/glance/parallel/inputs.md).
