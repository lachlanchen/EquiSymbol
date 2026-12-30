# How to compare every mark without reading every pair twice

[Comparison](protocol.md) · [Model](../../../equisymbol/word_displacement.py) · [Proof](../../../research/formal/WordDisplacement.lean) · [Kernel check](kernel.json) · [Numerical checks](../../../research/word_displacement/test_attention.py)

Imagine one line of a form with a label at the left and three readings at the right. An attention head may favor entries below the label, above it, or in the same row. A run of writing may itself span more than one region. The model needs a comparison between distributions of positions.

## One trigonometric moment per frequency

For a run let $p_i$ be the reciprocal of the number of marks with a location on the page, or zero for each unlocated mark. In an empty or unlocated run all weights are zero. The observation of a mark is its photographed center on one axis, measured relative to the page center in half-page units. The document camera quantizes these coordinates. An all-zero five-field measurement records no location. In particular the question makes no contribution to this extra layout term.

Use $x_i$ for this coordinate multiplied by one frequency. Record

$$
 (C_x,S_x)=\left(\sum_i p_i\cos x_i,\quad\sum_i p_i\sin x_i\right).
$$

The query emits $(aC_x-bS_x,aS_x+bC_x)$ and the key $(C_y,S_y)$. Their inner product is exactly

$$
 \sum_{i,j} p_i q_j [a\cos(y_j-x_i)+b\sin(y_j-x_i)].
$$

Expand the products of sums and apply the angle subtraction identities. The result applies to runs of different lengths. Negating the query sine changes each difference into a sum, preserving arithmetic cost. The even term can reward alignment and the odd term can distinguish directions. These are learned preferences. Neither term tells the model which axis or direction resolves a given question.

**Why these two parameters?** For one frequency take any real two-by-two matrix acting bilinearly on these moments. Require its score to survive a simultaneous quarter turn of the two moment vectors. Applying this to the basis pairs gives equal diagonal coefficients and opposite off-diagonal coefficients. These two identities suffice for every common rotation. The Lean results `forced` and `sufficient` characterize this family. This is a statement within a frequency. It is not a uniqueness theorem over all possible layout mechanisms.

**Why not use the mean position?** Two marks at phases $-\pi$ and $\pi$ have mean phase zero. Against a key at phase zero and $a=1,b=0$, their mean score is $-1$. Taking the cosine at their center gives $+1$. Both compressed coordinates are needed to preserve directional comparisons. The averages combine across subgroups in proportion to their counts. This identity holds before the attention softmax. A finite set of moments does not determine an entire image.

## Cost and limits

At each of four layers, twelve heads alternate axes and use $\pi$ times 1, 2, 4 and 8. The extra eight query coordinates per head are scaled by the square root of the original width, 32. Keys need no scaling. Padding the values with zeros and retaining the original attention scale preserves the content logit while adding the exact real-arithmetic comparison. Extra parameters total $4\cdot12\cdot4\cdot2=384$. The local dot product is 40 terms long in place of 32. The reader still performs quadratic attention across runs in a window and sends information between windows using the shared page memory. The added path requires no materialized attention bias matrix.

The co-translation property concerns only the added score with domain, masks and memberships held fixed. Moving a word in an actual image may change recognition, cropping, window boundaries or quantization. The retained content path also sees absolute geometry. None of the proofs can certify that the selected answer is correct. We compare with explicit paired sums in double precision, their gradients, the masked attention output in three dtypes and the original four-layer body at initialization.
