# When can one reading replace several?

Consider an encoder that reads a question, the text it concerns and several possible answers on the same sheet. Sharing a hidden state across answers can change what the model computes. In an ordinary bidirectional transformer the question representation in the second layer already depends on the answer in the first. Two conflicting answers can require different question representations.

The [layer code](../../../equisymbol/branches/network.py) rules out only two information paths. Common tokens cannot attend to answer tokens. One answer cannot attend to another. Within a branch, every position can attend to the full passage, question and that branch, including itself. A layer's updates to passage and question use exactly the same keys and values, in the same order, for every branch.

## A projection that commutes with depth

Write $P$ for the common sequence of positions, $A_j$ for branch $j$, and $R_j$ for projection to $(P,A_j)$. A sequence includes its markers, absolute positions within the private example and type embeddings. The packed computation restarts the private answer positions at $|P|$ on **each** branch. The order on the full sheet can therefore change without changing those positions. For fixed per-layer functions $F_k$, the masked packed update $T_k$ and the private update $U_k$ obey

$$R_j T_k(X) = U_k(R_j X).$$

In [Lean](../../../research/formal/BranchReading.lean), the key list consists of labelled elements of arbitrary type. The proof removes all elements except the common prefix and a single matching label, using uniqueness of labels in the layout. The two visible lists are equal **before** applying the layer. This covers a softmax over the visible positions with any key, query and value maps, residuals and pointwise normalization. Induction gives the identity through any number of layers. The result holds even when two layouts have entirely different other branches. It preserves each score, including ties. The categorical probability can still change because the normalization sums over the alternatives present.

Applying the same differentiable loss to a fixed set of raw scores gives the same gradient wherever it exists. The Lean result is equality of functions before applying any common functional. Stochastic layers must receive the same masks on matching positions. Ordinary training dropout drawn independently in repeated examples can change the updates. Our two actual fits compare different information paths. Only the inference control called Repeat duplicates the input with exactly the same trained weights and information paths.

The [tests](../../../tests/test_branch_reading.py) compare input and parameter gradients through the actual attention blocks without dropout. Floating point kernels can change with the tensor layout. For two score vectors separated by at most $e$ in every coordinate, the original winner remains unique if the top gap exceeds $2e$. We check this sufficient condition on individual observed score vectors. Agreement is also counted when the gap is smaller.

## Computational boundary

For $p$ common positions and branch lengths $w_i$ including markers, packing saves $(n-1)p$ projections per layer. Dense masking can nevertheless waste work on invisible cells. The attention area saved over unpadded independent copies is

$$\sum_i(p+w_i)^2 - (p+\sum_i w_i)^2 = (n-1)p^2+\sum_i w_i^2-(\sum_i w_i)^2.$$

The right hand side can be negative on short pages with many long alternatives. Timing includes the shared camera, positioning, encoding the winning marks, reconstructing them from the packet and emitting the PNG. Counts of attention positions alone cannot predict that elapsed time. A [kernel replay](proof.json) records all thirteen conclusions with source hashes.
