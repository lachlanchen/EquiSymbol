# When a second look has value

[Trial](protocol.md) · [Lean 4.12](../../../research/formal/Reconsideration.lean) · [Kernel audit](proof.json)

A reader sees an uncertain stroke, for example the middle character of a room number. It issues a first reading. A second image might distinguish zero from the letter O. Sometimes the second view makes the reader change a correct answer to a wrong one. The question is how much information the reader needs to decide **which changes to keep**.

## The exact cost of an information boundary

Hold everything visible before a new view fixed. In the finer representation let $i$ index distinguishable observations, such as the two strips of answer marks and their relation to the page. Let

$$
 d_i=P(i)\,\mathbb E[\text{new credit}-\text{first credit}\mid i].
$$

For a cell of zero probability take $d_i=0$. With unit credit for a right answer, $d_i$ is the probability of gaining a hit in the cell minus the probability of losing one. No independence is required. The credit can instead be a fractional agreement with several people.

Let $P=\sum_i(d_i)_+$ and $N=\sum_i(-d_i)_+$, where $(x)_+=\max(x,0)$. The better decision made before the observation earns $(P-N)_+$ above the first answer. A reader that knows which changes are favourable conditional on the observation earns $P$. The value of the finer decision relative to the best advance commitment is

$$
 P-(P-N)_+=\min(P,N)
   =\tfrac12\left(\sum_i |d_i|-\left|\sum_i d_i\right|\right).
$$

Thus a second representation helps this decision precisely when the signs differ across observations with nonzero gain. Even a high disagreement rate can be worth nothing. If every change helps, accepting every change is already optimal.

Now put the observations through any deterministic encoding $f$. For example, discard marks and keep a transcription. The loss of achievable gain is exactly

$$
 \sum_i (d_i)_+-\sum_z\left(\sum_{i:f(i)=z}d_i\right)_+
 =\sum_z\min\left(\sum_{i:f(i)=z}(d_i)_+,\sum_{i:f(i)=z}(-d_i)_+\right).
$$

Every observation contributes once. Sign cancellation within a code is the entire price. Returning the **same spelling** for two different-looking marks does not establish a cost. One needs a decision that ought to differ. With two equally likely states and opposite unit corrections the price of merging them is one half. The proof is a finite decision result, closely related to the [comparison of experiments](https://doi.org/10.1214/aoms/1177729032). It gives no lower bound on the utility of a particular trained visual model.

## Choosing where to look

For view $a$ with fixed cost $c_a$, let $s_{ai}$ be the predicted gain signal after seeing it. It can be computed from the two model replies and the pixels. Issue the new reading just when this signal is positive. Let $V_a$ be the expected improvement conditional on current evidence, subtracting cost, and $V_a^*$ its value with the right conditional decisions. Then

$$
 V_a^*-V_a=\sum_i\left[(d_{ai})_+-\mathbf1_{s_{ai}>0}d_{ai}\right]
 \le \sum_i|d_{ai}-s_{ai}|.
$$

For a predictor of conditional gain, multiply each signal by cell probability in the bound. This leaves the decision unchanged. Forecast $V$, the value of the actual decision after a second look, from the first observation. The target is the realised change under a decision trained on other photographs. Squared loss identifies a weighted mean when total weight is positive. Include stopping as an action with value zero.

If $p$ maximises the forecast $F$, then for **any** comparator $a$,

$$
 V_a^*-V_p\le \sum_i|d_{ai}-s_{ai}|+|V_a-F_a|+|F_p-V_p|.
$$

Only the comparator needs an explicit bound on its later decision error. The chosen action's forecast already targets its realised policy. In contrast, fitting a forecast to the better of two hindsight answers makes every loss disappear. That target can recommend another observation even when the deployed checker loses credit on average.

The twenty checked results include the exact information price, the sign condition, the forecast bound and a two-observation witness. They use only the standard Lean axioms in the accompanying audit. The learned network, floating-point execution and sampling assumptions are outside the proof.
