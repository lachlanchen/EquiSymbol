# What can the next question distinguish?

[Comparison](protocol.md) · [Nine Lean results](../../../research/formal/RepeatedQuotation.lean) · [Kernel check](proof.json)

Consider one site on a printed page and scores $s_i$ for its possible identity. Fix a reference index $j$. A reader may ask how likely this site is to match any mark $i$ in a future question. Write $p_i$ for that probability. Then

$$\frac{p_i}{p_j}=\exp(s_i-s_j).$$

Two score vectors agree on **every possible singleton question** if and only if they differ by a single common additive constant. In one direction take ratios and use the injectivity of the exponential. In the other, a common translation multiplies every weight and the partition sum by the same factor. All ties and all strict orders agree. Thus the centred scores are a complete invariant for this matching interface. This does not give a lower bound on memory. Network scores can lie in a much smaller family.

## A representation available before any question

At an observed site retain its visual key $x$ and its gap flag. The reader already stores the projected alphabet keys $k_i$. Write $s_i=\lambda x^\top k_i$. Keep a maximum $h$, the first winning address, and $Z=\sum_i\exp(s_i-h)$. To append a new, disjoint block with revised maximum $h'$, multiply the old sum by $\exp(h-h')$ and add the new shifted weights. This avoids materialising a page by alphabet table. For any later query mark, compute $\exp(s_i-h)/Z$ on demand. Repeating a mark asks for its probability again without changing the denominator. A detected space keeps the reader's separate deterministic rule.

In the [geometry reader](../../../equisymbol/phrase_system.py), the language input at a site is the embedding of its winner. Question links use probabilities, and the output also retains the original pixels. A soft weighted average over all value vectors is discarded before the language model reads it. This average can be omitted throughout the optical pass. A reader consuming that average, or an edit of the underlying pixels while reusing an old key, would require a different argument.

The theorem **dialogue** permits each new question to depend on the full preceding answer history. It assumes that the decoder's other inputs and rule are fixed. With the same probability function it therefore gives the same transcript. Real-arithmetic equality does not imply equality of floating-point kernels. The [matched replay](protocol.md) compares physical files and numerical metadata on complete pages.
