# What the two observations measure

[Plan](protocol.md) · [Earlier visual field](../reading-field/principle.md) · [Source](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/)

## Measuring a whole region without reading the answer

Use a full-page grid of at most 512 cells from the [earlier fixed grid](../../../equisymbol/visual_dialogue/reading_field.py). It preserves aspect as closely as possible with a penalty for unused sites. A cell contains the source pixels whose centres fall within its normalised rectangle. For example, pixel $x$ belongs to column $\lfloor(2x+1)w/(2W)\rfloor$ when the photograph is $W$ pixels wide and the grid has $w$ columns. Use these integer assignments for both the fitted fraction and the expansion to the final mask. Visual preprocessing for the transformer is unchanged. Take the raw axes in which the publisher supplies the masks and verify dimensions. The released training and validation JSON files contain 6,494 and 1,131 nonempty questions with ten replies each. Exclude the separate test member from processing.

For each merged site take the rotary query-key inner products after head scaling in all 36 blocks and all 32 heads. Take the queries at the first image's closing marker and at the last prompt position. The question appears as print after the first image. Call the two observations $u_i,v_i$. Take a signed difference within each head. This cancels common log evidence, in the sense of the log odds contrast in the [previous comparison](../reading-field/principle.md). Store the two readings as binary16 before either training or use. Standardise $u,v$ and $v-u$ channel by channel with training-site means and population standard deviations, flooring each standard deviation at 0.001.

The positional features are $1,x,y,x^2,y^2$ at the site centre on axes from −1 to 1. Include them in every model. Paired and Independent additionally take standardised $u$ and standardised $v-u$. Before takes standardised $u$ and its difference from the 3 by 3 neighbourhood mean. After uses $v$ in this same construction. Include the centre once and omit neighbours outside the rectangle. A linear field therefore has 2,309 parameters, or five with location alone. In the deployed form absorb means and scales into slopes and intercept. No per-heading vocabulary or table of image labels is needed.

## Occupation and interaction

Let $p_i$ be the fraction of time a two-state site is occupied under a product approximation. The effective field $h_i$ sets the ratio of forward and reverse rates to $\exp(h_i)$. At balance the fluxes $(1-p_i)\,\exp(h_i)$ and $p_i$ coincide, giving $p_i=\sigma(h_i)$. This is a mathematical model for local interaction. No biochemical rates are estimated from people. Local competition in visual receptive fields motivates the centre and surround features. Neighbouring occupancy is a distinct effect.

For a symmetric adjacency $W$ with weights $1/4$ between orthogonal neighbours, diagonal zero and row sums at most one, write $m_i=2p_i-1$. Consider the dimensionless free energy
$$
 F(p)=\sum_i\{p_i\log p_i+(1-p_i)\log(1-p_i)-b_i p_i\}
 -\frac g4\sum_{ij}W_{ij}m_i m_j.
$$
Differentiating the two appearances of each site gives $\partial_i F=\log(p_i/(1-p_i))-b_i-g(Wm)_i$. The diagonal entropy curvature is at least four and the interaction has spectral norm at most $2g$. For $g=1.5$ this is strictly convex in the interior. A minimum is interior for finite $b$. The stationary condition is the simultaneous update in the plan. A sigmoid has derivative at most $1/4$ so the update contracts the maximum norm by at most $3/4$. Iterate 96 times in binary64 from the uncoupled prediction for reporting. Count threshold ambiguities using the observed final residual and a separate rounding allowance. A numerical ambiguity is retained, with the prescribed final comparison. Do not interpret a small fixed-point residual as evidence about human labels.

Training uses the finite occupancies themselves for neighbours. This is a conditional logistic objective and differs from differentiating through the equilibrium. Minimise mean cell cross-entropy within each photograph, averaged over photographs. Use a common training-only permutation stream from NumPy PCG64 seed 1200425. Ten passes with batches of 32 photographs, including each short final batch. Initialise all fitted coefficients at zero. Use AdamW with $\beta=(0.9,0.999)$, epsilon $10^{-8}$, decay 0.01 and an independent gradient norm cap of 1 per fit. Set the rate to 0.002 at the first update and reduce it by cosine to 0.0001 at the last. Fit the five models in parallel on the same recorded inputs. Keep the last weights only for measurement.

## Separation of evidence and generation

Take both measurements in the ordinary first forward call of the writer. Remove the measurement hooks after the first position. Neither answer text nor a later key enters a field. Supply the same photographic phrase instruction and the ink reader's original answer interface. Use the official annotation order within each split. Skip equal strings under lowercase and whitespace folding to find the cyclic donor. Use the same mask solver, weights and projection on that intervention. The early observation theoretically precedes the changed question. Report discrepancies caused by the numerical program separately.

Validation answers and masks live in the publisher archives. Only question, source address, photograph and size enter validation input projection. Check each raw emitted glyph packet, question and source identity, spatial prediction, mask digest and intervention identity before joining references. Report measurements on the original images and separately under the interventions. The output region is a suggestion for inspecting the scene. The claim that humans use a comparable computation would require separate experiments.
