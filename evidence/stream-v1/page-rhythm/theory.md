# What an answer-blind detector can cost

[Lean 4.12 source](../../../research/formal/PageRhythm.lean) · [kernel audit](proof.json)

Imagine an oracle that moves every grid and retains all other input. It knows the printing method only. Let $a,b$ be the conditional grid and other masses under the **balanced** distribution of examples, and let $p=a-b$. For a feature score $z$ the population squared risk is exactly $1-p^2+(z-p)^2$. A sign error costs at most the square root of the excess squared risk in conditional classification regret. This explains the target of the regression. It does not imply calibration after a change of task or font.

There is a separate deterministic statement about the actual decoder. Fix a batch placement. On a question let $a,b$ now be its two answer scores on the raw and moved view, and $c,d$ the same scores on reversed choices, all between zero and one. Each order is routed separately with scores $x,y$. For shared rendering class $t\in\{-1,1\}$ the maximal loss in the product of the two answer scores, relative to a reader given the true layout, is bounded by

$$
R_{\rm layout} - R_{\rm automatic} \leq (x-t)^2+(y-t)^2.
$$

Indeed a route error requires a unit score residual and changing either factor costs at most one. The coefficient is sharp even for binary accuracy. A grid with the first margin exactly zero can lose a perfect pair on a single wrong decision. Lean proves the bound for all nonnegative weights over any finite panel. The script reports its right side on the actual test prints, where squared residuals can be quite different from those on the fitting photographs.

This is a bound relative to a particular policy. The last theorem constructs perfect layout prediction and a strictly inferior reading to the unmoved page. Testing semantic gains against the original and separately checking the protected face are therefore essential.
