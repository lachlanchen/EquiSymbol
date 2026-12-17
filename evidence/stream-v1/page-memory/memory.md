# When a question needs evidence across a page

[Design and criteria](protocol.md) · [Training projection](training.json) · [Replay](replay.json) · [Reader](../../../equisymbol/whole_page.py) · [Attention](../../../equisymbol/page_memory.py)

A line at the bottom of an invoice can qualify a charge near the top. Even if a reader can choose a string from either region, a final choice over local scores need not let one region change the interpretation of the other. Page sends evidence in both directions through 32 memory vectors at two depths in a four-block language model. Local has the same modules and parameters. Only the domain of each memory changes.

## Why count the ink once?

Let \(i\) index a physical document mark, \(C_i\) the windows containing it and \(r\) a run of adjacent marks in one window. Assign the run a base weight

\[
 m_r = \sum_{i\in r}|C_i|^{-1}.
\]

The runs partition each window's document positions. Summing over all runs gives \(\sum_i\sum_{w\in C_i}|C_i|^{-1}=N\), the number of observed document marks. The repeated question affects each contextual representation. It has zero direct weight in this sum.

For a memory slot with log weights \(a_r\) and values \(v_r\), read

\[
 z = \frac{\sum_r m_r \exp(a_r)v_r}{\sum_r m_r\exp(a_r)}.
\]

The coefficients are positive on the contributing runs and sum to one. Expanding the numerator in marks gives the average over available window views of each mark's *unnormalized* contribution. Copying identical evidence with its original total weight split among copies leaves both sums invariant. Moving a window boundary may change the phrase or surrounding evidence, so this does not imply invariance to arbitrary cuts.

Within a window compute the maximum \(b_w\) over contributing runs, the vector sum \(A_w\) and scalar sum \(B_w\) using \(\exp(a_r-b_w)\). Set \(b=\max_w b_w\) within a request. Multiplying the two sums by \(\exp(b_w-b)\) before adding them gives the same ratio. All exponent arguments are nonpositive. Each phrase learns a new mixture of the resulting 32 vectors. At fixed weights the derivative of \(z\) with respect to \(v_r\) is its normalized weight times the identity. Across a cut that derivative is zero for Local and positive along each value coordinate for Page. The final readout can still learn to ignore this path.

The memory operation is linear in the number of runs at fixed slot count and channel width. Ordinary attention remains quadratic *inside* each field. Interval normalization and the original camera are also charged. Both models use inverse coverage. Comparing them tests the reach of the memory alone.

## Checks before fitting

The training projection preserves 101,663,428 observations in 33,221,885 run positions. Replaying the 137,542 fields in each of six orders verified 825,252 field addresses. A temporary four-layer slice of the earlier [Bound model](../visual-phrases/) checked the forward and backward paths. The two grouping rules gave identical scores on one field. On a 1,633-mark example spanning two fields, the largest difference in scores after three temporary updates was 0.0644. Those weights were discarded. Separate [tests](../../../research/page_memory/test_memory.py) compare both values and gradients with direct calculation.

The [combined reader](../../../equisymbol/whole_page.py) keeps the original cutouts alongside the current visual reading. Each request uses the same language weights through either camera. The supplied scan camera has a restricted printed alphabet. An unrecognized image can survive in the original stream even when its spelling is unavailable. The model can only point to a contiguous interval up to 96 marks in the document task. Preserving an image is weaker than understanding it.

## How to interpret the comparison

The [joint check](../../../research/page_memory/seal.py) authenticates both types of input, the unmodified answer pixels, the working marks and the output location before the new reference join. The [document score](../../../research/page_memory/scans.py) keeps questions about one source document together in a paired bootstrap. The [paragraph score](../../../research/page_memory/lines.py) checks both the word and the physical marks independently against the original page. Camera errors count even if specifying the right layout by hand would have recovered the answer. All 5,349 scan questions and all 385 printed articles belong to shared validation benchmarks. Earlier results on them were already known when designing this model.
