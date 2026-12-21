# Reuse by cutting back to the page

[Experiment](protocol.md) · [Nine Lean declarations](../../../research/formal/ReadingDesk.lean) · [Kernel output](proof.json)

A single conversation can alternate between questions about a shared image and questions about earlier answers. Let $p$ denote the complete visual page through its final image delimiter. Let $s$ contain everything after that delimiter, including the previous answer as recovered from its visible feedback. A column contains all cached keys and values for one position. Write $C(x)$ for the list of columns after reading $x$ from an empty state.

Assume a causal append rule. Reading one new input appends one column which is a deterministic function of the previous columns and the new input. The input includes the embedding and position. Then for every $s$,

$$\operatorname{take}_{|p|} C(ps)=C(p).$$

Each extension appends a suffix. Induction therefore proves the identity, including for arbitrary numbers of generated glyphs. For a follow-up, append to the current state. For an independent turn, take the prefix view and append to that view. Induction over any sequence of those choices gives exactly the state obtained by replaying the desired transcript from the beginning. In particular the first answer has no influence on the independent request. Any deterministic output map applied to that state inherits the identity.

Keep the view on the **latest** branch. If both histories had separate arrays of fixed-width columns, their joint cost would be $(2|p|+|s|)b$ bytes for $b$ bytes per column. The view occupies $(|p|+|s|)b$ bytes of column data in total. For 36 layers, eight key/value heads, 128 coordinates and two bytes per coordinate, $b = 147{,}456$. A 2,560-position prefix saves 360 MiB of resident key and value data. Measure actual prefix lengths, allocated storage and peak memory separately. This comparison assumes a separate state for the open page and one for dialogue. It gives no intrinsic speed guarantee.

## Conditions at the visual boundary

1. Compute the entire page in isolation first. Global attention within an image is allowed. Its output and the complete position grid must remain fixed. Two pictures can have identical placeholder sequences and different pixels. Using length alone to validate a cache hit fails whenever two such pages yield different answers.
2. Only the causal language stack extends the stored columns. A follow-up reads the previous generated segmentation. A fresh question reads none of it. A new page or viewing budget needs a new visual prefix. No vocabulary address for an unknown picture is required.
3. New writes go to a separate branch. First verify and commit the new root view and only then release the old branch. Failed requests must leave the previous branch intact. This can briefly require more memory than the resident count.
4. Prefix equality is a mathematical statement about an append rule. Equivalence of the actual tensor implementation, including limited precision and caches wrapped by third-party software, needs numerical checks. Equivalence of outputs does not imply that the model answered a question correctly.
