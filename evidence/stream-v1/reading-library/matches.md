# When a sparse page index gives the same matches

A proposal for a mark may be uncertain. If letter directions have probabilities \(x_i\) and \(y_i\) at two positions, their match weight is the sum of \(x_i y_i\) over the directions they share. Unreadable mass makes no contribution. For independent draws this is the probability of the same identifiable direction. It can differ from the match between the two most likely directions.

The [index](../../../equisymbol/document_eye/index.py) visits only the postings for proposed question directions. It sums every coincident contribution at a page position before it propagates the match in reading order. For local weight \(m_{i,j}\) the recurrence is

\[
R_{0,j}=1,\qquad
R_{i+1,j}=m_{i,j}\left(4R_{i,j-1}+R_{i,j-2}\right)/5.
\]

For a triple, the two transitions have four possibilities, with weights 16, 4, 4 and 1 divided by 25. Removing all zero matches keeps the result unchanged. Blank separators matter. With one empty site, a perfect match at the end of a page and one at the start of the next page can still score 1/5 as a pair. Two consecutive zero sites erase dependence on all earlier pages, regardless of run length. Address allocation in the implementation inserts both.

## Quantization

Round each of the five proposed directions to one of the two adjoining byte values, distributing any remaining units to the largest remainders. Divide by 255. For distinct proposed directions this changes each coordinate by at most 1/255. The change in the inner product is bounded by 2/255 because each vector has total mass at most one. Taking a convex combination of the predecessors preserves any uniform bound, and multiplying by the new match introduces at most the new local error. The result for a run of length \(n\) is \(2n/255\), independent of the alphabet size or the number of possible placements. A difference above 12/255 orders two local triples unambiguously in real arithmetic. The corpus frequencies, length normalization and trained page weights come later. They can change the page order.

[Lean 4.12 checked thirteen results](kernel.json), including the endpoint bound, the four terms of the triple and separation at page boundaries. The [formal source](../../../research/formal/ReadingLibrary.lean) uses real arithmetic and assumes the stated coordinate errors. The [numerical check](../../../research/reading_library/check_chain.py) took the first 16 photographed training documents in stored order, with their ordinary printed questions and separately with the first 16 detected marks of each picture as a query. All were crossed against all 16 pages. It checked distinct proposals, the integer apportionment, and a dense four-placement expansion on each page separately against the joined index.

| Query | Position pairs | Nonzero triples | Greatest change from rounding a triple |
|---|---:|---:|---:|
| Printed question | 6,264,348 | 6,264 | 0.00440045 |
| Photographed prefix | 9,216,512 | 16,881 | 0.00877867 |

The largest difference between the sparse and dense computations **after the same rounding** was 4.45 × 10⁻¹⁶ or less over 46,442,580 scalar comparisons. These [checks](chain.json) concern representation and arithmetic on training examples. Document search and answer quality need their own evaluation.
