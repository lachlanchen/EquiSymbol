# Does the missing print teach more than a weight for each page?

[Main plan](protocol.md) · [Model and training](method.md)

This is an additional comparison fixed before forming the training targets or fitting a contextual projection for the new drawings. The line detector has finished training. The original decisions and required tests in the main plan stand. No extra page, answer, source model call or choice of checkpoint is allowed. The 128 and 338 articles are earlier material with the exposure described in the [source record](printing.md).

## A distinction the two losses alone cannot make

Let the intact visual state of the $i$th replaced word be $t_i$ with $d=2048$ coordinates. Write $e_i=p_i-1_{i=y}$ for the residual at candidate $i$. The residuals sum to zero. Put $D_{ij}=\|t_i-t_j\|^2/(2d)$. Expanding the square gives

$$
L=\|\textstyle\sum_i e_i t_i\|^2/d
=-\sum_{i,j}e_i e_j D_{ij}.
$$

The squared error on a predicted representation can therefore be calculated with just the pairwise distances. With two proposed answers this equals $D_{12}\sum_i e_i^2$ exactly. It can change the relative weight of a training example, even though it cannot distinguish the two directions of the change. With three or more positions, relative distances within a page may carry information too.

Equidistant codes of pairwise squared separation $2d$ reduce the loss to the multiclass Brier score $\sum_i e_i^2$. This is the quadratic score for a finite event space, with sign and additive constant chosen for minimisation. See [Gneiting and Raftery, 2007](https://www.tandfonline.com/doi/full/10.1198/016214506000001437). It requires no global list of signs. The positions available on the current page suffice. The regression target is the address of a known training answer. It would be misleading to call this an unsupervised reading experiment.

## Five losses

Repeat **Predict** and **Place** from the main plan. Add the following three arms. All five optimise the same projections of the common-frame pixels and question. Hold initialization, curriculum, number of updates, inference and every intervention fixed.

* **Equi** uses $\sum_i e_i^2$ with no intact vectors or other scale factors in the loss. It is computed directly on probabilities. The common initialization was originally trained with visual evidence. This is a control for the new update alone.
* **Scale** multiplies Equi by the arithmetic mean of the off-diagonal $D_{ij}$ within the page. It has the average distance and the between-page variation of the latent loss. It loses the correspondence of specific distances to particular words.
* **Rotate** shifts the intact vectors cyclically among the slots of each page. Set the offset to one plus the integer represented by the first eight hexadecimal digits of the study hash of “rotate” and the training key, modulo the number of slots minus one. The same permutation applies to both questions and to prediction and target. It preserves the entire set of distances and changes their correspondence. It leaves the two-slot loss intact.

Reconstruct the target geometry on all teaching pages. Check the exact algebra separately from binary rounding. Report numerical error on fixed probabilities and the variation of within-page distances by number of slots.

## What changes the interpretation?

Use the registered shuffle seed 1200408 and four more consecutive seeds 1200409 through 1200412. Only the order of training pages changes. Reuse the primary two fits on the original order. Do not select, vote or ensemble. Use one set of identical unpadded frozen features per test turn. Preserve the primary five-arm predictions. Save the query and sampled candidate vectors privately before opening any references. Fit all controls before producing test predictions. Check that the primary heads on the saved vectors give the very same choices. Report all seeds. Require complete outputs and the original primary freeze before opening any references.

For each article, average the original all-four decisions over shuffles and, where applicable, both prints. Use the primary paired resampling procedure, stratified separately by language and panel. Report the per-seed counts, all ten paired contrasts with two-sided 95% intervals, and the observed contrast range over training orders. Intervals describe the articles conditional on these fits. A second descriptive table by print will make any dependence on print apparent.

1. Only support a benefit of specific within-page geometry when Predict has positive lower bounds against both Scale and Rotate on each of English and Chinese in each of the two panels. A result against Place alone cannot establish it.
2. Only support a benefit of the retained overall scale when Scale has a positive lower bound against Equi on those same four groups.
3. Treat a teacher-free **new update** as competitive within five percentage points if the lower bounds for Equi minus Predict and Equi minus Place exceed minus .05 on all four groups. This fixed tolerance corresponds to at most one lost strict page in twenty. A failed comparison is inconclusive unless the entire interval is beyond the tolerance. This is a separate efficiency question. Report teacher acquisition and programme costs alongside the identical sizes at inference.

No single positive interval elsewhere changes a decision. Show German and Spanish separately. Test the same loss on the same primary panel, so improvement in the general reading of arbitrary pages is outside the scope of this experiment. Keep the outcome and retain the existing primary reader decision whatever the result. Use the same one-core, one-card, duration and memory limits per stage.
