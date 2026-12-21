# When two answers try to use the same ink

[Experiment](protocol.md) · [Lean source](../../../research/formal/AmountReader.lean) · [Lean 4.12 check](proof.json)

A till can print “10.00” on each of two lines. Both lines can be needed. Equating their transcriptions destroys the distinction between a payment and a total. A learner should be able to put substantial mass on the same visible string twice while assigning the two roles to distinct source occurrences.

## States

Take $d$ roles and $n$ proposed sites. A site is a particular occurrence on the page. It can remain unused or take one of the roles still free. A role left over at the end is vacant. With $a_{ij}$ the score advantage of binding role $i$ to site $j$ over leaving $i$ vacant, write $w_{ij}=\exp(a_{ij})$. These odds are dimensionless. Adding any common constant to all scores of one role, including its vacancy score, has no effect.

A history $h$ gets weight $\prod_{(i,j)\in h}w_{ij}$. This is a finite Gibbs distribution with energy $-\sum_{(i,j)\in h}a_{ij}$ in thermal units. In the competitive binding description the statistical weights of unused sites and free roles are one. No two roles can occupy the same site. Two proposed sites may still overlap. Whether the coordinates actually separate the printed occurrences is an empirical question.

## From all histories to a small table

For a suffix beginning at site $j$, and available set $S$, use

$$
Z_j(S)=Z_{j+1}(S)+\sum_{i\in S} w_{ij} Z_{j+1}(S\setminus\{i\}),\qquad Z_{n+1}(S)=1.
$$

The first term leaves this site alone. Every other term removes its occupant before reading the next column. The alternatives are disjoint. In Lean, **admissible**, **consumed** and **once** check the supports. **partition** proves equality between this recurrence and exhaustive summation. **vacant** and **normalized** cover the denominator, including a page with no readable numbers. Replacing addition of alternatives by maximum gives an attained optimum, even with ties (**empty_optimum**, **best_step**). Storing its first choice at each state is enough to backtrack the assignment.

There are only $2^d$ states at a site. For five roles this gives 32 sums and at most 80 occupied transitions for a new site. The total work grows linearly with the number of sites. The roles are the small dimension. The cost is exponential in their number. This does not solve unrestricted matching at a constant cost.

## Learning

At the first site the weight of all histories with occupant $i$, divided by the whole partition sum, is

$$
\Pr(i,1)=\frac{w_{i1} Z_2(S\setminus\{i\})}{Z_1(S)}.
$$

**occupied** proves this sum. **vacancy_update** gives an exact finite difference. Increasing $w_{i1}$ by $\delta$ changes the total by $\delta Z_2(S\setminus\{i\})$. Differentiation with respect to the log weight gives the marginal probability. The same argument applies after moving any specified site to the front, since permuting sites bijects the assignments and preserves their products. For an annotated legal assignment the loss is the log of the partition sum minus the sum of its log weights. The gradient at a link is its marginal probability minus its observed incidence. We check differentiation and the other site orders against direct enumeration in executable tests. The finite identities above are the mechanically checked part.

The coupling can change a confident answer. Consider two roles with relative weights $(9,8)$ and $(7,1)$ at the same two sites. The independent winners reuse the first site. Under exclusion the best pair has weight $8\cdot 7=56$, whereas giving the first site to the first role yields at most $9$. If both sites spell “10.00”, this switch can repair the location without changing a single character.

For fixed scores the joint law is the independent law conditioned on no collision. The probability of every positive feasible assignment strictly increases if the independent law gives positive mass to a collision (**conditioning_gain**). This inequality is about a supplied path. It does not imply higher field accuracy after re-training or justify a location the detector has missed. The mass of a displayed strip sums over all its witnesses (**visible_mass**). We retain a single joint assignment for inspection, so the selected occurrence is explicit. A maximizer of the assignment need not be a maximizer of the displayed string.
