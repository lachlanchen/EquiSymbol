# Is the writer anticipating particular pictures?

A forecast can score well against a state difference without anticipating the reply. Let the clean teacher start at $x$ and end at $y$. If $x$ and $y$ have equal nonzero norms and angle $\theta>0$, the trivial forecast $-x$ has cosine $\sin(\theta/2)$ with $y-x$. At a right angle the cosine is already $1/\sqrt{2}$. We will measure this baseline.

This is a prospective diagnostic of the [eight-step objective](../protocol.md), registered before the first new translation outputs or forecast fit. It neither selects a model nor changes the free-writing decision. Authenticate the original and forecast translation releases, their scores and the final training states first. Use no interim predictor, new fit or answer correction.

## Hold the question fixed

Keep all 1,024 bilingual pairs from the registered evaluation. For each corpus in OPUS, FLORES order, take adjacent nonoverlapping pairs of sentences in their existing order and keep the two language directions together. For a given direction, both original reference translations must have at least eight Unicode code points. Print exactly the first eight without normalization, each as one original training-bank picture. Require all sixteen drawings to exist and the two eight-picture streams to differ. If any check fails, record the reason for that direction and skip both members without repair. Keep eligible directions even if the other is absent. Preserve aliases.

For each prompt take the terminal Shared model's 384-dimensional state $x$ before its first decision, then its state $y$ after the eight correct stamps, and $z$ after eight stamps from the neighbouring item. These are equal-length histories on the **same** page. Repeat reciprocally on the neighbouring page. Use the exact draw feedback path even for a picture the writer could have copied. History ends with the eighth picture. Give each of the three students only the page and the initial event. Recover its discarded predictor from the signed terminal optimizer snapshot for analysis only. Require agreement with the terminal predictor digest and the deployed student. Run in evaluation mode, binary32 CPU. Compute contrasts in binary64.

## Separate movement from evidence

Write $N(a)$ for a unit vector, or zero at a zero vector. Let $u$ be the normalized forecast, $a=N(x)$ and $b=N(y-z)$. Record the cosine to $y-x$ for both $u$ and $-a$, the paired advantage $u^\top b$, and
$$
 m=(u-(u^\top a)a)^\top b .
$$
The last measure removes the contribution parallel to $x$ and preserves the magnitude of the residual. A predictor proportional to $x$ scores zero. Exchanging the two endings reverses its sign. Report the removed component, the count of exact zero directions and the maximum error in this decomposition. Report positive, negative and tied margins separately. Include ties at zero. Confirm the two teacher passes have the same initial state and compare the direct draw history with the public visual replay on the first eligible example in each language and corpus.

## Analysis and limits

Average the two reciprocal margins within each pair and direction. Average over retained pairs within direction and give equal weight to the four groups. Resample 256 pair indices within each corpus with replacement, carrying both directions, their eligibility, the reciprocal prompts and all conditions together. Use 10,000 draws, NumPy PCG64(8125934), OPUS then FLORES. Report two-sided 95% percentiles. Require at least 128 eligible pairs per group and a strictly positive lower endpoint for Ahead, Ahead minus Displaced and Ahead minus Detached on $m$ before claiming better alignment in this diagnostic. Detached learned the correctly aligned forecast as well. If that comparison fails we have no evidence that sending the gradient through the writer improved this measure.

This is a comparison of supplied openings in one state space. The source can imply which topic, length or script to expect. Results do not establish semantic equivalence or a causal contribution to free generation. Keep the original supervised and displaced task tests decisive. Only aggregate results and file hashes leave the workstation. Bound the diagnostic to one CPU, 8 GiB RAM, no GPU, no swap and one hour. Keep a separate read-only arithmetic replay on the same limits.
