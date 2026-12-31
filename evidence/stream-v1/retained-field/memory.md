# What must an open page remember?

A question may contain a mark that no preceding question has used. For a reader that looks up the probability of every matching mark, preserving the most likely transcription leaves that question unresolved. Two page locations may agree on the transcription and differ on the probability of every alternative.

[Lean source](../../../research/formal/ReadingMemory.lean) · [Kernel report](kernel.json) · [Contrast matrix check](coefficients.json) · [Executable check](../../../research/retained_field/coefficients.py)

## A test for discarding information

At one measured position, let $k_i$ be the visual key for class $i$. Let the two candidate page memories produce positive probabilities $p_i,q_i$ from the same alphabet, scale and class prior. With $x$ the difference of their projected descriptors, including scale, we have

$$\log p_i-\log q_i=\langle x,k_i\rangle+a,$$

where the change of normalizer is independent of $i$. An exact memory reduction preserves the probability of every future class query **if and only if** $\langle x,k_i\rangle$ is the same for every class. A projection that discards a direction orthogonal to all pairwise key differences satisfies the criterion. Deleting a shared logit offset is one example.

There is a second test using $\mu(p)=\sum_i p_i k_i$. Equal mean keys identify equal distributions within this family. For the proof, sum the contrast against $p-q$. The normalizer cancels and the result is

$$\sum_i(p_i-q_i)(\log p_i-\log q_i)=\langle x,\mu(p)-\mu(q)\rangle.$$

Each summand on the left is nonnegative and vanishes only when the corresponding probabilities agree. This is the finite exponential-family identity for the Jeffreys divergence ([Nielsen, Proposition 1](https://arxiv.org/pdf/2107.05901#page=7)). For background on mean parameters see [Wainwright and Jordan, Section 3.4](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf#page=71). Our application is a criterion for reusing the optical state with arbitrary later questions. It does not require independent key coordinates or an invertible camera.

The mean of an unrelated **language value** can fail the test. Assign two classes distinct keys, identical values and opposite probabilities of 0.8 and 0.2. Their language averages coincide. A question about the first class distinguishes the two readings. Likewise, a hard spacing decision, latent location, picture without a label or subsequent edit needs separate treatment. The application keeps adjacent evidence, location bounds and edits alongside the camera states it uses to reconstruct probabilities. It does not solve an inverse problem at each turn.

## An exact case for equidistant outputs

Suppose the Gram matrix has diagonal $D$, constant off-diagonal $B$ and $D\ne B$. Then for any normalized distribution,

$$p_i=(\langle k_i,\mu(p)\rangle-B)/(D-B).$$

The [line camera](../../../equisymbol/line_encoder.py) uses 97 rows of the centered simplex as a fixed logit contrast. Here $D=96/97$, $B=-1/97$. The learned projection from 192 features uses $193\times96=18{,}528$ coefficients including bias. A full affine head uses 18,721. The difference is 193 trainable scalars in this layer (1.03%). The current implementation also stores 9,312 fixed contrast entries while running. The head by itself provides no large reduction in model size.

For a numerical check, we formed and read back the mean for each of the 97 point masses, all 4,656 uniform pairs and the uniform law on the whole alphabet. We rounded only the basis, then evaluated the products in binary64. Maximum absolute probability errors were $4.45\times10^{-16}$ or less in binary64, $5.88\times10^{-8}$ or less with binary32 coefficients and $4.81\times10^{-4}$ or less with binary16 coefficients. No selected class lay outside the true maximal set. With binary32 coefficients, 4,656 of the 4,754 sets of maximizers nevertheless changed, and 4,753 rows had a small negative entry. The numerical calculation is a stress test of the inverse formula. Deployed class probabilities still come from the normalized model. Algebraic equivalence supplies no floating-point tie guarantee.

The eight checked declarations cover the log-linear contrast, divergence identity, coordinate argument, equality criteria and exact equidistant readout. The kernel checks real arithmetic. The execution tests separately evaluate image locations, visual replies and spelling.

```bash
python research/check_stream_theory.py ReadingMemory
```
