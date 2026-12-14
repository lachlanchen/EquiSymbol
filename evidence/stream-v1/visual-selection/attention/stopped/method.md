# Which readings can change a quotation?

Suppose an interval on the page receives visual logit 10. Another receives 6. Even if the language model gave probability one to the second answer and zero to the first, the second logit could reach only $6+\log 32\approx 9.47$. There is no need to run a language model on that alternative. With logits 10 and 9, both still have a chance.

## All possible winners

Write $s_i$ for the score at a printed address and $x_i$ for the camera's proposed spelling there. Let $G_i$ be the probability of its canonical action sequence including termination, conditional on the entire estimated article and question. If a complete call is unavailable set $G_i=0$. The separate first-token comparison replaces $G_i$ with the probability of the first token alone. In both cases the adjusted score is

$$ t_i=s_i+\log(1+31G_i). $$

The [Lean proof](../../../../../research/formal/StreamStoppedChoice.lean) uses $0\le G_i\le1$. In particular $s_i\le t_i\le s_i+\log32$. Choose a visual maximizer $a$. Any global winner must have $s_i+\log32\ge s_a$. The code retains equality and an extra $10^{-8}$ in log-score units. Replacing $G_i$ by zero outside this set leaves *every* maximizer unchanged, including ties. Equal estimated strings get the same adjustment within the same prompt. Two different drawings can therefore keep their visual ordering even when their proposed names agree. The same argument applies to the marginal distribution of first tokens. The [audit](../../../theory/stopped-choice.json) covers 11 theorems.

## Probability and numerical error

The implementation records the softmax probability of the winner in the sparse law, where an omitted interval keeps its unadjusted weight. This generally overestimates the probability under the full law. With all weights measured relative to the same maximum, let $D$ be the sparse sum and $T$ the omitted contribution inside $D$. The missing adjustment lies in $[0,31T]$. The winner's full probability lies between $1/(D+31T)$ and $1/D$. Its strongest competitor has score at most the maximum of the observed runner-up and the largest omitted visual score plus $\log32$.

Numerical differences in the language model are a separate issue. If changing an evaluation raises each term of a path's log probability by at most $d_j\ge0$, its score can increase by at most $\sum_j d_j$. This follows by multiplying probabilities by the corresponding exponential factors. A gap strictly larger than the combined possible upward and downward errors preserves an ordering. The [inference code](../../../../../research/emit_stream_stopped_choice.py) checks every 128th request by evaluating each surviving spelling in a separate causal forward pass. This measures actual drift on a subset. Neither the kernel nor this measurement establishes a bound for all hardware or a claim of improved understanding.

The [selection code](../../../../../radial/stream_interval_likelihood.py) returns an address. The writer decodes that address against the original image cells. Any transcription error can affect the address, but it cannot replace strokes inside the interval at that address.
