# What equal spacing buys

The model can exchange a symbol as an integer, as a signed binary word, or through the text and image encoders. The distinction matters for compression. The long code provides error correction at the interface. The main network learns shorter, unequal vectors whose distances can adapt to the corpus.

## Transport

Write $a,k$ as 14-bit strings and set $w_a(k)=(-1)^{\langle a,k\rangle}$. For each $k$ transmit $w_a(k)$ and its negative. The two wires have inverse signs, so the word always has 16,384 of each sign. Distinct words have zero inner product. Each of their 16,384 differing coordinates contributes four to the squared Euclidean distance. This holds for any choice of model weights or token counts. Equal sign counts do not imply equal frequencies of words or uniform predicted probabilities.

[StreamCode.lean](../../../research/formal/StreamCode.lean) proves the inner products, exact linear recovery, distances, correction radius and sharpness, and equivalence of the butterfly transform to all correlations. Assign the first wire to Boolean true in the proof. For received binary values $p,q$ encoded with 0 as positive, its signed difference is $(1-2p)-(1-2q)=2(q-p)$. The [decoder](../../../radial/stream_symbols.py) starts there, then runs 14 butterfly stages. Each signed sum has magnitude at most 32,768 on binary inputs, inside the signed 32-bit range. Any 8,191 bit flips in a content word leave its original address strictly closer than all others. At 8,192 flips a tie is possible. The decoder rejects ties, unrecoverable radii and reserved addresses. Beyond the guarantee, a different content address can be returned. The code offers no authentication.

The [numerical audit](../equidistance.json) computes all 268,435,456 inner products. It checks real line and layout streams and 2,438 corrupted words at the guaranteed radius. A packed code costs 4,096 bytes per symbol. An ordinary address occupies two bytes. The signed form is optional and never stored as a trainable table.

## Learning

[StreamDimension.lean](../../../research/formal/StreamDimension.lean) proves that $N$ mutually equidistant points at positive separation in $\mathbb R^d$ require $d\ge N-1$. To see why, append a coordinate equal to one. Any dependence with coefficients $c_j$ must then obey $\sum_j c_j=0$. Its weighted squared distances from any one point have the same sum, independent of the point. Equal spacing makes that sum $-r c_i$ at point $i$, with $r$ the squared separation. Thus every coefficient is equal, hence zero. In particular **no 640-dimensional realization preserves all 16,384 exact distances**. The result leaves approximate spacing and other metrics open.

The rare-symbol predictor uses a $12{,}288\times320$ table $A$ and a $320\times640$ projection $U$. The theorem `score_without_materializing` shows that one may score all rare rows by $A(Uh)$ in real arithmetic. The work of constructing $AU$ for each request disappears. Floating-point contraction can change the last bits. Compared with a tied full 640-wide table the [implementation](../../../radial/stream_language.py) saves $12{,}288(640-320)-320\cdot640=3{,}727{,}360$ learned scalars. This reduces a comparable 83,251,840-parameter backbone to 79,524,480. It does not account for vision, the optional address head or external resources. The [matched runs](../symbol/README.md) show why savings alone are insufficient.

## Verification

The [audit](code.json) covers 25 theorems in two independent files. The trusted axiom set is limited to propositional extensionality, classical choice and quotient soundness. These are Lean proofs of mathematical statements, separate from tests of the Python implementation. With Lean 4.12.0 and the mathlib build in the manifest, run from the repository root

```sh
python -m research.check_stream_theory --lean /path/to/lean --mathlib-project /path/to/ilm_theory --output /tmp/code.json
cmp /tmp/code.json evidence/stream-v1/theory/code.json
```

## What changes when two printed shapes look alike?

In the training parameterization the effective dictionary is $K=D+s\Phi B$ with fixed shape measurements $\Phi$ and $s=1/4$. For a gradient $G$ with respect to $K$, updating both learned tables together by gradient descent gives

$$\Delta K=-\eta(I+s^2\Phi\Phi^\top)G.$$

The shared term lets an update reach a row with no direct gradient. It improves the first-order **training** descent at equal learning rate when the shared gradient is nonzero. A separate gradient can have the opposite sign. The [Lean file](../../../research/formal/StreamTransfer.lean) and [nine checks](kernel.json) establish the identities and the counterexample. Adaptive optimization and generalization need measurement.

The [fixed experiment](../shape-transfer-plan.md) asks which direction lowers development loss most when each effective dictionary moves an equal distance of 0.001. On the [8,192-update state](transfer-8192.json) plain descent lowered the mean by 13.32 millionths of a nat per token. Adding shape information lowered it by 11.49, and permuting shapes gave 11.17. The fresh first Adam step gave 1.16, 1.47 and 1.34 respectively. Under Adam, the true shape direction beat plain on 11 of 13 sources (mean difference 0.306 millionths, bootstrap interval 0.173 to 0.441). Against permuted shapes the difference was 0.129 (−0.056 to 0.340). The controls do not isolate a semantic advantage of visual similarity. These small changes concern a single displacement on monitored data with reset optimizer state. The training run retained its actual moments.

At [32,768 updates](transfer-32768.json) the respective improvements for plain, real and permuted shapes were 12.92, 11.43 and 10.76 millionths of a nat for ordinary descent and 0.567, 0.912 and 0.738 for the fresh Adam step. For Adam the shape advantage over plain persisted on 10 of 13 sources (mean 0.344, interval 0.105 to 0.592 millionths). The advantage over a permutation appeared on seven sources (0.173, −0.162 to 0.550 millionths). Matching step length changed the interpretation. The same ordering at both snapshots is compatible with an effect of updating two tables, even if the particular visual neighbours contribute little. The snapshots share training history and evaluation addresses.
