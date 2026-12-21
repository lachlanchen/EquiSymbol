# Reading a short answer in a longer response

[Model](../../../equisymbol/answer_ink.py) · [Training](../../../research/visible_answer/train.py) · [Tests](../../../tests/test_visible_answer.py) · [Study design](protocol.md)

Consider a writer that returns a sequence of $n$ visible cells. A quotation is a nonempty interval of that sequence. Two identical answers at different places are different quotations. We keep those occurrences separate because each refers back to its own pixels.

## One distribution, including repeated answers

At position $i$ the reader emits scores $a_i$ for starting a quotation and $b_i$ for ending one. Use inclusive endpoints below. For $1\le i\le j\le n$ define

$$
P(i,j)=\frac{\exp(a_i+b_j)}{Z},\qquad
Z=\sum_{j=1}^{n} e^{b_j}\left(\sum_{i=1}^{j}e^{a_i}\right).
$$

Each legal interval has exactly one end. Grouping by that end gives the sum above, so the mass is one and reversed intervals have zero probability. Conditioning independent start and end draws on legal order gives the same law. If the set $S$ of accepted positions is nonempty the loss is

$$
\mathcal L=\log Z-\log\sum_{(i,j)\in S}e^{a_i+b_j}.
$$

This credits multiple appearances of a value. The derivative with respect to $a_i$ is $P(\mathrm{start}=i)-P(\mathrm{start}=i\mid S)$, by differentiating each log sum. The end derivative has the same form. Enumerating candidates takes quadratic space if each pair has an explicit score. Log prefix sums for $a$ and a reduction over $j$ compute the denominator in $O(n)$ work. The sparse numerator costs $O(|S|)$. The implementation processes padded batches with the same mask at every layer. The public interval uses the first included and first excluded index, counting from zero.

## Exact choice under the model

For a fixed end $j$, the largest score attainable is $b_j+\max_{i\leq j}a_i$. A prefix maximum supplies every such value. Taking the earliest maximizing end, then the earliest maximizing start in that prefix, returns a joint mode in linear time. We report its probability as the probability of a position. Another occurrence of the same text could add to the probability of a wording. Neither probability estimates correctness of a mathematical argument.

## A limitation a model cannot train away

Give each isolated question two different prints. An answer copied from one stream cannot contain a correct complete occurrence that the writer never supplied. Let $A_v$ indicate an acceptable occurrence and a valid stop on print $v$. Let $D_v$ indicate successful delivery with the required boundaries. By construction $D_v\leq A_v$, hence

$$
\sum_q D_1(q)D_2(q)\leq\sum_q A_1(q)A_2(q).
$$

The difference counts questions where the writer made both answers available and the reader failed to return at least one of them. The other misses require a change in the writer, the information it receives or how it stops. A last-number heuristic can sometimes score a digit inside another value. The occurrence condition excludes that shortcut.

## How much does ink add?

A luminance view at 12 by 12 samples per cell enters a 32-channel projection alongside seven position and length features. Four residual convolutions of width five, with dilations 1, 2, 4 and 8, cover at most 61 adjacent cells per location. The global normalization still compares every legal endpoint. The control zeros only the luminance samples. Identical initialization, ordering, objective and training cost limits give both readers the same opportunity to learn where an answer usually appears.

The selected marks come from the original stream, including their colour and dimensions. The printed preview may rescale them. Inspect the EQG payload for exact pixels. This operation can be applied to a reply written by another model. It has no access to inputs that were absent from that reply.
