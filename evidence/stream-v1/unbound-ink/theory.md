# What changes when the reader sees more detail?

[Reading experiment](protocol.md) · [Lean](../../../research/formal/UnboundInk.lean) · [Checked declarations](proof.json) · [Refinement inside a run](../interval-fibres/theory.md)

Suppose the word *theatre* fits between two plausible boundaries in a picture. The eye may be uncertain about where that word ends. Having four plausible cuts gives the eye a problem to resolve. Those four possibilities are weak evidence for *four independent occurrences* of the word.

## Separate existence and precision

In statistical mechanics, mutually exclusive states contribute their weights once to a partition function. [Bintu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3482385/) discuss the probability that a site is occupied using this rule. The reading problem requires one extra level of resolution. The language model evaluates a set of occupied states. The visual system names a detailed state within that set. We borrow the normalization and its response to competition. Neither state has a concentration or an energy measured in the laboratory.

Let the unoccupied weight be $N>0$ and the occupied weights be $a_i>0$. Write $Z=\sum_i a_i$. Suppose a refinement maps each occupied address into cuts with conditional probabilities $q_{ij}$. Then

$$
\sum_i\sum_j a_iq_{ij}=Z,\qquad
\Pr(\text{occupied})=\frac{Z}{N+Z}.
$$

This statement holds with different numbers of cuts at different sites. Suppose the new reader changes the distribution over sites too. For any normalized conditional law $p$ on all legal cuts the **unique** joint distribution preserving the occupied probability and this conditional law assigns an individual cut $c$ mass $Zp_c/(N+Z)$ and absence mass $N/(N+Z)$. This follows by multiplying out the conditional probabilities. It leaves room for a visual layer to move its attention to a different word without changing the evidence for existence.

The reward is one for choosing the correct location and one for correctly withholding a quotation, zero otherwise. Conditional on this model, choose the best cut and release it precisely when

$$
\log Z-\log N+\log\max_c p_c\ \geq\ 0.
$$

The equality convention releases the tie. This assumes mutually exclusive true locations. Several publisher-approved spans, imperfect training, and a greater cost of missing a correct location can all matter in practice. The experiment therefore also reports thresholds constrained by earlier calibration cases.

## Two falsifiable consequences

Give each of $d_i$ possible cuts the entire weight $a_i$. The occupied weight inflates to $Z'=\sum_i d_i a_i$. It is at most $(\max_i d_i)Z$ and exceeds $Z$ if any site has two alternatives. At a fixed threshold this can only increase releases for the same $p$. A change of decision is possible for any positive winner mass whenever $Z'>Z$. For example, let $Z=2,N=3$, and give four cuts probabilities $1/2,1/4,1/8,1/8$. The unoccupied state wins by 3 to 1 under conservation, while repeating the entire weight four times gives the best cut weight 4. The leading cut has not moved. Calibration can erase a *constant* multiplier, so the variation between pages is important.

If the weights change from $uZ$ to $vZ$ at fixed $N$, the exact change of occupancy is

$$
\frac{NZ(v-u)}{(N+vZ)(N+uZ)} .
$$

At the crossing $Z=N$ the product of the occupied and empty probabilities reaches its upper bound $1/4$. More generally, when the change in the empty weight and each individual occupied weight is at most $\varepsilon$, maximizing the perturbed weights costs at most $2\varepsilon$ in the original weight units. Divide by the original total to obtain a probability bound. A strict lead above $2\varepsilon$ therefore protects the decision and location together. The bound covers a fixed set of legal addresses. Losing a glyph in segmentation can change that set.

The [Lean file](../../../research/formal/UnboundInk.lean) proves the mass identities, competition, inequalities, decision and stability results for real numbers. It does not certify the calibration, training trajectories, GPU arithmetic or the suitability of BERT's initial position as a physical observation of absence.
