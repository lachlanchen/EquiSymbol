# A correct number and its explanation

[Design](protocol.md) · [Code](../../../research/reading_quantities/learning.py) · [Lean](../../../research/formal/ReadingQuantities.lean) · [Audit](kernel.json) · [Tests](../../../tests/test_reading_quantities.py)

A reader can get **4** by selecting a printed **4**, recalling a constant, or taking **9 − 5**. The visible answer alone does not distinguish those routes. The existing reader [pools compatible numerical actions](../paragraph-arithmetic/). It displays the strongest individual route to the chosen result. The new experiment changes the training event while keeping that decision rule fixed.

For one authentic equation, let $A$ contain the distinct actions that use its two values and its operation. Let $B$ contain all other numerical actions with the correct answer. Let $a,b$ denote their respective sums of joint action probabilities. Each unordered pair has a unique upper-triangular address. Equal digits at different locations can describe the same quantity, so a single equation may allow several pairs.

The loss for the calculation exceeds the number loss by

$$
-\log a+\log(a+b)=-\log\frac{a}{a+b}.
$$

The common positive-answer and script terms cancel. The difference is zero precisely when there is no mass on the other routes. The additional term is the surprisal of the annotated calculation given a correct number. No extra position labels are required.

## What the display guarantees

Suppose the reader selects the correct numerical result. Write $k=|A|$. If $a>kb$, the strongest contributing route must be in $A$, even under adversarial tie breaking. Otherwise a winning route in $B$ would bound each term of $A$ by $b$, making $a\leq kb$. Equivalently, the conditional mass of $A$ must strictly exceed $k/(k+1)$ for this guarantee. The strict bound cannot be weakened in general. Giving each of the $k$ compatible routes and a single incompatible route mass $c>0$ permits a tie at the boundary.

For instance, take two compatible routes of mass $1/4$ each and an incompatible route of mass $3/8$, leaving $1/8$ for other answers. The correct result wins with mass $7/8$. Its displayed witness is wrong, even though more than half its mass comes from compatible routes.

The [kernel check](kernel.json) covers finite unions, the logarithmic identity and its sign and equality case, the strict guarantee and its threshold, the equal-weight sum and the numerical inequalities in this example. The tests separately check forward probabilities and gradients against explicit pair enumeration, including matched zeroes and padded cells. This guarantee concerns a particular result class, conditional on an annotated equation. It cannot certify that a model reads a photograph correctly or that the annotation is the only defensible explanation.
