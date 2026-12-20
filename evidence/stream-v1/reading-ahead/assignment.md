# Does the predictor tell the two answers apart?

[Learning rule](protocol.md) · [Predictor and diagnostic](../../../research/reading_ahead/forecast.py) · [Formal derivation](../../../research/formal/ReadingAhead.lean) · [Kernel check](proof.json)

Two questions can concern the same thing while requiring different answers. Predicting the same topic for both misses the distinction. The training diagnostic compares the two possible assignments of the answers. It can run before the writer emits a single mark.

Let the normalized predictions for two requests be $u,v$ and the two distinct answer directions $h,k$. Use the four entries of the predictor's score table $a,b,c,d$ in row order. The correct entries lie on the diagonal. A correct assignment beats the exchange if

$$
S=(a-b)+(d-c)=\langle u-v,h-k\rangle / \tau > 0.
$$

The score cancels every bias depending on the question alone or the answer alone. Identical predictions give zero even if both strongly favor a common topic. Increasing the margin requires a change that points along the difference between the answers.

## A training certificate with a sharp threshold

Let $p,q$ be the probabilities assigned to the two correct entries by the full softmax over distinct answers in the current update. The normalizers can contain any number of additional answers. The two ratios of wrong to right probability are $r=\exp(b-a)$ and $s=\exp(c-d)$. We have $p(1+r)\leq 1$ and $q(1+s)\leq1$. Since $rs=\exp(-S)$, the arithmetic and geometric mean inequality gives

$$
p q \big(1+\exp(-S/2)\big)^2 \leq 1.
$$

Hence $pq>1/4$ certifies a correct assignment. Equivalently, the mean of the two prediction losses is below $\log 2$ nats. The constant is sharp since two uniform binary rows attain $1/4$ with a tied assignment. More generally a binary table with zeros on the diagonal and $-S/2$ on each off-diagonal attains the bound at every margin. This explains why adding extra answers to the denominator cannot produce a spurious certificate.

In the training log, `above_quarter` counts these certificates for pairs with different answers. It is a lower bound on positive assignments, checked against the margins in the same update. Duplicate answers share one class. The identities above hold in real arithmetic. The instrumentation uses the actual floating-point logits with double precision for the diagnostic. Neither positive assignment nor even a certificate says that the free decoder will finish the answer. A separate comparison tests what the reader writes.

To replay all eight statements with Lean 4.12 and the adjacent ILM mathlib checkout, run `python research/check_stream_theory.py ReadingAhead`. The diagnostic has no role at inference.
