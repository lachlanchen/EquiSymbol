# Which part of visual feedback determines the next words?

[Free answers](protocol.md) · [Mechanism](method.md)

This diagnostic follows the direct test of attachment. A shifted row can change whether a caption fits even when the address is still available. That comparison alone cannot distinguish a consistent signal in the returned appearance from an arbitrary disturbance. Before either fit, specify the following separate test of the two terminal models. No additional training, no new tuning and no use in model selection.

For each of 128 pages and both languages take the *same* neutral pictured question and the same two preceding marks $a,b$ in the signed [source cohort](sources.json). Use the exact two caption continuations from that intervention, including terminal close. Compute negative log likelihood in natural units, without loss on the supplied picture. Given address $i$ and the visual state of row $j$, put

$$D_{ij}=\mathrm{NLL}(b\mid i,j)-\mathrm{NLL}(a\mid i,j).$$

Use all four combinations. Obtain the off-diagonal by exchanging only the two pooled vectors before any caption decisions. The page, language, preceding physical marks and every other state remain as before. Under address-only feedback compute the two distinct states, repeating the result for the absent visual input. Under both models batch the two preceding marks crossed with the two continuation strings in a fixed order. Use batches with identical shapes for matched and exchanged conditions. Compute cross entropy in float32, summing caption costs in float64. Log the original rows and costs in private. Do this only after the native release and grades are sealed.

Report the following three contrasts separately.

$$A=(D_{aa}+D_{ab}-D_{ba}-D_{bb})/4,\quad V=(D_{aa}-D_{ab}+D_{ba}-D_{bb})/4,\quad I=(D_{aa}-D_{ab}-D_{ba}+D_{bb})/4.$$

The matched log margin is $D_{aa}-D_{bb}=2(A+V)$. Opposing the cues gives $D_{ab}-D_{ba}=2(A-V)$. A positive $V$ favors the name corresponding to the visual input, averaged over the two numbers, after cancelling source-independent preference for one label. An interaction $I$ changes how strongly the visual contrast acts at the two addresses. Neither sign implies successful unconstrained generation.

Report unweighted means of the two languages per family, then equal-family means and 10,000 two-sided percentile draws per domain, PCG64 seed 1200370. Count strict, tied and reversed paired assignments and both row-wise choices. Retain tiny margins and disclose the smallest nonzero values. Do not declare a visual preference without positive lower limits for $V$ in both domains. Check address identity $V=I=0$, the two margin identities and agreement of the source addresses with the original intervention. Use at most one RTX 4090, 19 GiB allocated device memory, one CPU core, 20 GiB host, zero swap, four hours.
