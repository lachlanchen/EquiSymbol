# One decision changes at most one subsequent location correction

Fix the visual inputs, the weights and every control except the chosen reading mode. The turn encoder uses at most the current and the immediately preceding **user question**. Both modes keep that question and discard the answer after delivery. In the [Motion law](../../../equisymbol/turn_reader.py) the location distribution written at turn $i$ is a softmax of a local prediction $f_i$. It is independent of the location distribution arriving at that turn. That incoming distribution can change the answer scores. The quotation reader writes nothing. Thus the incoming state at $i+1$ is either empty or $\operatorname{softmax}(f_i)$, regardless of the number of preceding questions. A reader which writes the reweighted distribution back would lack this property.

Call the scores for a quotation, entry to Motion and continued Motion $J_i,E_i,M_i$. The first and every independent question have $E_i=M_i$. Let $z_i$ be one for Motion and zero for Joint, with $z_0=0$ at the start of a run. Then the reward is exactly

$$
J_i + z_i(M_i-J_i) + z_i(1-z_{i-1})(E_i-M_i).
$$

The second term gives the effect of selecting the reader under its own uninterrupted history. The third gives the change caused by an absent location on entry. Its sign is unrestricted. Predicting corpus identity accurately need not maximize this reward.

For a fixed list of actual user requests, let $V_i(b)$ be the best obtainable sum from $i$ onwards given the preceding mode $b$. With a zero terminal value, a backwards pass suffices.

$$
V_i(b)=\max\{J_i+V_{i+1}(0),\ (1-b)E_i+bM_i+V_{i+1}(1)\}.
$$

Two running values give the exact optimum in linear time. This result even allows a choice informed by all later questions and the answers. Separately choosing the best of three responses per turn can overstate it. If the first question needs a quotation and the second only succeeds with location memory, the relaxed score can be two while no consistent policy gets more than one.

The [Lean source](../../../research/formal/ConditionalReading.lean) proves the state collapse for the stated write rule, the reward identity, the upper bound and its attainment, and the strict two-turn example. It also bounds absolute error in an ideal nearest reconstruction of a weight difference by the block maximum divided by fourteen. The numerical check separately allows for rounding to the restored tensor type. A margin at the answer layer can protect an ordering if both scores move by less than half the margin. A bound on a *weight* alone gives no such assurance. The [kernel record](kernel.json) lists the nine declarations. The mathematical model assumes successful captures and fixed score functions. A reset breaks a sequence into independent runs.
