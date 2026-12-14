# Which labels can still win after compression?

[The block comparison](plan.md) uses the distance between an exact and a compressed class direction to bound the error on a unit query. Suppose their inner product is \(c\), and the query scores \(s\) against the compressed direction. Orthogonal projection along that direction puts the exact score in

\[
  sc \ \pm\ \sqrt{(1-s^2)(1-c^2)} .
\]

Intersect this interval with the simpler distance bound and with \([-1,1]\). For any one query, every exact maximizer must have an upper endpoint at least as high as the largest lower endpoint. If only one label survives, it is the unique exact maximizer. If several survive, rescoring the survivors preserves all ties. This is a comparison with the original head. Neither certificate establishes a correct interpretation of the image.

Measure these statements after the independent [reader comparison](plan.md), on all originally registered test queries with the arm selected on validation. Count the worst violation, singletons, exact ties, agreement with the dense answer, number of retained candidates, and bytes for each option. Also try storing just **one byte per row** for the cosine converted to the interval \([0,255]\), rounded down. Widen each endpoint to include the full quantization bin. Compare the exact interval using an eight-byte cosine, the one-byte version and the distance bound. Use a \(10^{-9}\) margin in binary64 and recheck every query by exhaustive dense scoring. This is a numerical check, not a machine proof of floating-point rounding. Include the original full matrix in storage costs for fallback. The measured search must not alter the model selection or primary predictions.

Run on a single CPU core for up to 60 minutes, with 5 GiB RAM and zero swap. Stop before releasing numerical claims if any safe exclusion removes an exact winner, or any reported bound fails. Keep per-image ledgers private.
