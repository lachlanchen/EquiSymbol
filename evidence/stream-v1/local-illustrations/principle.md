# The value of a second look

[Protocol](protocol.md) · [Lean](../../../research/formal/AdaptiveReading.lean) · [Kernel report](proof.json) · [Sufficiency before the question](../open-sheet/state.md)

A first pass over a picture returns an observation $s(x)$. It may be a proposed subject or the absence of a readable mark. A second reader has access to the full photograph $x$. Write $F(x)$ for everything that must be reproduced, including the visible payload, heading and terminal status. Changing the definition of $F$ changes the problem. We exclude diagnostic clocks and an unused direction on an empty answer.

## Exact reproduction

A class with preview $s$ admits an exact early answer if and only if every photograph in that class has the same $F$. One differing pair proves necessity. For sufficiency choose any member and use its answer. Taking the early answer on every such class minimizes the cost of further observations for **any nonnegative cost per input** and given preview. The proof grants the decision rule free access to class constancy. Discovering it can itself be expensive.

For our task the necessary constancy follows from how the response is composed. Optical acceptance fixes the name $n$ before a search. The edition either returns a table or returns an absence under that name. Applying a permutation and emission law to the absent table always gives $(n,\varnothing)$, whatever direction the expensive reader would choose. This justifies skipping its call and keeping the name. Where a table exists, different requests for the same character can demand different orders. If the two paintings differ, a preview consisting only of the name and the table cannot answer both correctly. A rejected optical reading calls for the original spelling search. It does not establish the absence of an entry.

## Trading loss against resources

For a second question, allow different behavior. Define $A(s)$ and $B(s)$ as the conditional expected task losses of the cheap and full readers respectively. Charge $c(s)$ in the same units for the second pass. Without interactions between examples the optimal rule takes that pass precisely when

$$ A(s)-B(s)>c(s) $$

with either action at equality. The threshold minimizes the total under every nonnegative observed class weighting. The expression permits an energy or waiting cost with a fixed conversion price. A bound on the error of estimating **the difference** by $\epsilon$ bounds excess loss by $\epsilon$ even at a tie. Outside the width-$\epsilon$ band about the price there is no excess. These are pointwise statements. They assume valid conditional losses and error bounds. They give no guarantee of estimating them on a new writing system. The experiment tests exact deferral and an entirely local alternative separately. It does not estimate a tariff from the answers.

The eight results were checked with Lean 4.12. They concern the decision rules. Actual photographs, packet identities, speed, recognition and direction errors require measurement.
