# Can two photographs isolate the effect of a position?

Move each answer down one place, wrapping at the bottom. Let $x$ and $y$ denote the four letter scores before and after the move. Subtracting at a fixed physical position cancels a fixed location effect. If the content scores are $u$ and the page constants are $r,s$, the differences obey

$$d_j = x_j - y_j = u_j - u_{j-1} + r-s.$$

Read indices modulo four. Center the difference to remove the constant, sum from the first position through each position and center again. Each cumulative sum is $u_j-u_3$ in this model, so the estimated scores are exactly $u$ with its mean removed. The individual page constants remain unidentifiable. Rotating by two would leave two disconnected pairs of locations. Adding one constant on one pair and another on the other, then subtracting those shifts from their respective slot effects, preserves the observations. The same ambiguity exists on each disconnected cycle of a longer permutation.

**Two observations alone cannot test this explanation.** The first theorem shows that every observed difference fits the equations exactly after centering. Even with a large interaction, training residuals can vanish. That is why the training pilot reserves a third order. For each estimate $\hat u$, fit the slot effects by averaging the centered residuals on the first two orders. Compare predicted and observed centered logits on the reversed sheet with no further slot fit. Centering eliminates its page constant. A small third-order error still permits interactions that happen to cancel for this order.

## How much can the position effect change?

The explicit inverse is

$$\hat u_j=(3d_j-3d_{j+1}-d_{j+2}+d_{j+3})/8.$$

Its absolute row sum is one. If the difference between the two interaction vectors is bounded coordinatewise by $\epsilon$, each estimate moves at most $\epsilon$. The signs $(+,-,-,+)$ attain this error at the first position. A top margin above $2\epsilon$ therefore protects the choice. Separate errors of size $\delta$ on each of two images give the conservative requirement of $4\delta$. With no bound a content ranking can reverse.

[Lean source](../../../research/formal/ReadingCycle.lean) and [kernel audit](proof.json) give nine statements for four locations over the reals, including the explicit disconnected example, the saturated fit, the sharp bound and a reversal. [The executable inverse](../../../research/reading_cycle/inversion.py) uses binary64 on the teacher's four returned scores. [Tests](../../../tests/test_reading_cycle.py) compare against 250 synthetic sources with location offsets, all 16 error signs, an unused order, ties, source overlap, and the original printed cells. The proofs concern the additive hypothesis. They establish neither its validity for a neural model nor that a student can learn the scores.
