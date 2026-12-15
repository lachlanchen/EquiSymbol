# Which answers belong to one record?

The [two-address reader](../book/address/) predicts each interval separately. Either decision can be correct by itself while the pair belongs to two different entries. On a [change of layout](../book/address/portable/) no complete heading and date was recovered in twelve requests. A scoring rule should be able to use the grouping already present in an image without treating uncertain lines as permanent boundaries or dropping valid address combinations.

## Proposed change

Keep every existing address, refusal and network logit. Multiply the joint weight of a tuple by a known factor when **all** of its outputs refer to the same automatic group. Refusal is its own group. The neutral factor is one. Separate groups, unordered groups and mixed presence statuses stay possible. A visible address names a starting cell and a width. Invalid widths remain masked by the reader. The group is attached to the start. The model can assign arbitrary line, source-page or block labels, with no access to an answer label at inference.

Build sum and maximum reductions without constructing tuples. Support observed subsets of the addresses, first-address ties, impossible combinations and singleton batches. Derive marginal probabilities and verify the derivative of the normalizer. Prove the operation and storage counts. Keep original images separate from measurement and probability.

## Qualification

Before any page experiment compare the complete normalizer, every marginal, the optimum and its score, partial log loss and gradients against exhaustive enumeration on at least 256 independently drawn small batches, including two, three and four outputs. Require a maximum difference of 1e−10 in binary64 and identical optimum addresses. Include exact ties, unavailable addresses, the neutral factor, reordered groups, and low-precision inputs with extreme margins. For long fields compare linear sizes and times against independent outputs, including an ordinary page with 4,096 positions and a 32-way width. No speedup over independent selection is assumed. Use one CPU, no swap, 3 GiB and at most 10 minutes for this verification.

Accept the rule for a separately registered learning trial only on passing. A probability identity or a shorter loop does not prove an empirical advantage.

## Context

[Sarawagi & Cohen](https://proceedings.neurips.cc/paper_files/paper/2004/hash/eb06b9db06012a7a4179b8f3cb5384d3-Abstract.html) model variable-length segments. [DocVQA](https://arxiv.org/abs/2007.00398) studies questions on document images, and [Donut](https://arxiv.org/abs/2111.15664) learns to read documents directly from images. The operation tested here links multiple intervals that can overlap and can appear in arbitrary relative order. It exploits a simple group factor in a distribution over original image addresses. No claim of priority for sum–product inference is required.
