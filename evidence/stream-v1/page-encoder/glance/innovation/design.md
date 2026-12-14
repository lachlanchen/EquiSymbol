# Do changes to a visual question predict the answer boundary?

A [compact reader](../) took the first character of 小周 and missed the second. Across 529 additional Chinese articles the same reader got 14 answers right. On 374 English articles it got 109 right. Erasure affected both scores. A dependence on the question leaves open whether its most distinctive details can guide a cut. This experiment gives every passage cell an explicit measurement of how well it fits the whole visual question.

## The cost of adding one mark

All readings start with the identical final shifted reader. Let $h_i$ be its 64 contextual channels at the original physical address. Normalize these channels independently within each cell. Shared linear maps give each glyph a 16-dimensional unit key $k_i$ (zero maps to zero) and a 16-dimensional value $v_i$ bounded by a hyperbolic tangent. Only question positions enter the two sufficient statistics

$$
C=\sum k_i k_i^\top,\qquad B=\sum k_i v_i^\top .
$$

The primary model **Ridge** uses $A=I+C$. For each passage cell with key $k$ and value $v$, compute

$$
 y=B^\top A^{-1}k,\qquad \ell=k^\top A^{-1}k,\qquad
 d=(v-y)/\sqrt{1+\ell}.
$$

Each $d_j^2$ is the exact increase in minimized ridge loss for value column $j$ if this cell joins the question. Small residuals can identify repeated material. Large residuals can indicate missing information, irrelevant content or a bad image. Let the model learn how to use both. Concatenate the normalized state, $y,d,d^2,\ell$ and use a linear layer with 96 outputs, GELU and a zero-initialized 64-channel output layer. Add the result to the original passage state before scoring the two ends. Never take a gradient step at inference. Base states already contain contextual information from the entire page. The identity holds for fixed states, not after adding a cell and recomputing the encoder.

## Matched controls

* **More** is the existing [four-pass course](../parallel/) without a new head. It sets the cost of making a change.
* **Scalar** replaces $A$ throughout by $(1+\operatorname{tr}(C)/16)I$. It estimates one overall scale. It uses the same new weights, initialization and matrix of raw associations as Ridge.
* **Ridge** uses the whole matrix. Evaluate it a second time with the scalar approximation after fitting to separate the effect of the learned features from the use of a matrix at inference.

Keep the frozen data order of More, 14,830 steps, question and answer pairing, optimizer, learning rates, batch size, both printings and all valid answer locations. Train both new readers from the terminal shifted state. Seed only their shared initialization separately at 861406. Permit at most 405,661 learned parameters in either deployable model. Use no supplied answer string at inference. Make the primary comparison on XQuAD English and Chinese, one question and one article at a time. Require positive lower 95% bounds in each language over each of More, Scalar and the same model with its question erased. To claim retention against the original 40.57M reader require both paired lower bounds above −3 percentage points. Do not switch to a better checkpoint or a more favourable language. Report all contrasts including failures. For each language pool correct answers within an article, average these article rates equally, and draw 10,000 matched article bootstrap samples with PCG64 seed 861407. Also report all request counts. Treat the earlier 903 MLQA questions separately and repeat the same calculations there. Both panels have been used by this project. These experiments can guide design. A generalization claim requires new evidence.

Use only official training data, retaining the [frozen screens](../parallel/inputs.md). The protected DRCD test split stays closed. Freeze both runs before reading the scores. Reuse source orders, original pixels and control emissions when all their input identities agree. Keep all source wording, request identifiers and per-item values private. Record wall time, parameter count, resource peaks and observed deployment cost even if the decision fails. One RTX 4090 D, two host cores, 14 GiB host memory, zero swap, one hour per fit, 90 minutes for the joint release. Analysis uses one CPU and at most 6 GiB for up to 90 minutes per pass. Time each on the same 64 warm reading requests as the [small-reader study](../native.md). If either accuracy condition fails, keep the model experimental.

[Bidirectional Attention Flow](https://arxiv.org/abs/1611.01603) motivates direct contact between a question and its evidence. [Test-time regression](https://arxiv.org/abs/2501.12352) and [Kernel Ridge Attention](https://arxiv.org/abs/2611.23896) already frame attention as regression. The proposal here tests the cost of **admitting a candidate mark** to the question as an extra feature for reading the two ends of a glyph interval. The regression identity, the scalar control and an observed improvement in language performance are distinct claims.
