# Storing a new visual identity in 48 bytes

A new sign can have one example or several, with no transcription. The [encoder](../../../../radial/stream_open_sign.py) maps each drawing to a unit vector in 128 dimensions. Sum the vectors for one identity. Normalize after the addition. A printed name, an example chosen for display and the actual query pixels all live outside the resulting search vector. The example therefore remains quotable in its original form even after a poor match.

A single unit vector stored in binary32 occupies 512 bytes. Choosing the sign and one of four magnitudes for each coordinate costs 384 bits, or 48 bytes. The class count never enters the quantizer, and no coordinate table is necessary. To recover the direction, unpack the three bit planes and normalize. It is a lossy index of the **example**, separate from the equidistant addresses identifying slots in a reply.

## Finding the code

We use a finite version of [scaled codebook optimization](https://openaccess.thecvf.com/content/CVPR2021/papers/Idelbayev_Optimal_Quantization_Using_Scaled_Codebook_CVPR_2021_paper.pdf) for cosine matching. Fix the sign in each coordinate to match a nonzero input vector $x$ (a zero coordinate uses the positive sign). Each coordinate's magnitude begins at one and can increase to 3, 5 and 7. Each of these three increments adds $g=2|x_i|$ to the dot product and costs $c=8j$ in squared norm, for $j=1,2,3$.

For a set $S$ of increments, write $A=\sum_i|x_i|+\sum_{S}g$ and $D=128+\sum_{S}c$. The objective is $A^2/D$, since the input norm is fixed. For any candidate with ratio $t=A/D$, the score equals $t(2A-tD)$. With $t$ fixed, every increment satisfying $2g>tc$ raises $2A-tD$. Discard the rest. This gives a prefix in decreasing order of $g/c$, with less expensive changes first on each coordinate. The resulting vector has score at least the original score, by the square identity

$$
(A')^2/D'-t(2A'-tD')=(A'-tD')^2/D'\ge 0.
$$

The maximum over the starting point and at most 384 updates therefore attains the optimum over all $8^{128}$ codes. For a binary32 input we use a common integer denominator, sort by integer $6|x_i|/j$ in those units and compare scores by cross multiplication. This avoids ambiguous floating-point comparisons even at tied thresholds. Zero-gain increments can be ignored. The same rule applies after a new drawing is added to one slot. All other slots retain exactly their earlier bytes.

## Limits and checks

The [Lean module](../../../../research/formal/StreamOpenSign.lean) proves the threshold domination, legal order, incremental costs and a strict rank bound in real arithmetic. If two score changes have magnitudes at most $e$ and $f$, a strict gap greater than $e+f$ prevents reversal. An optimal code for each individual vector gives no automatic guarantee about the order of different vectors. The [kernel audit](../../theory/open-sign.json) covers eight declarations. The [implementation tests](../../../../tests/test_stream_open_sign.py) separately compare all 4,096 codewords for each of 287 nonzero four-coordinate inputs and exercise subnormal coordinates, slot insertion and tied scores. These checks cover the mathematics and implementation of the finite sweep. They supply no estimate of recognition accuracy.
