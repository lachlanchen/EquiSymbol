# The missing probability in a quotation

The score at the most likely pair of endpoints tells us how well those positions compete with other positions. A second quantity is needed to compare them with returning nothing.

Write \(f_i>0\) for the mass of each legal interval, \(s=\sum_i f_i\) and \(b>0\) for the mass of no quotation. At inference, the reader uses the sum of the two boundary logits at the first position for \(\log b\). A positive training event can include repeated occurrences with combined mass \(g\). Its negative log probability decomposes as

\[
  -\log \frac g{s+b}
   = -\log\frac g{s} - \log\frac s{s+b}.
\]

The first term locates the answer given that one exists. The second asks whether any visible answer exists. On a negative the cost is \(-\log(b/(s+b))\). Both training costs in the experiment carry the same factor \(1/2\). The point of the factor is to keep the average per boundary on the scale of the earlier reader.

Suppose a correct quotation has utility \(u>0\), a correct refusal has utility 1, and other actions give zero. With exact probabilities and a unique correct answer location, the action with higher expected utility quotes the best interval of mass \(a\) when \(\log a-\log b>-\log u\). We use the same comparison with an empirical calibration threshold. The utility interpretation is conditional on a calibrated distribution and mutually exclusive correct outcomes. Multiple valid positions can make location accuracy different from the probability that the words occur anywhere.

## A limit on the conditional rule

Scale all the visible masses by a constant. The entire conditional distribution on intervals stays unchanged. For any proposed best mass \(a>0\), choose first the scale \(b/(2a)\), then \(2b/a\). With the same background mass the best visible mass moves from \(b/2\) to \(2b\). A rule that sees only the normalized visible distribution must take the same action both times, even if given every component of that distribution. This is a representational limitation. Whether training exploits the missing degree of freedom on real pages is a separate measurement.

The [nine Lean results](../../../research/formal/EmptyInterval.lean) include finite normalization, the event decomposition, the two-scale construction and sufficient stability margins. The [kernel receipt](proof.json) records the toolchain and axioms. The proofs concern positive real masses. The [executable checks](../../../tests/test_empty_interval.py) compare values and gradients with explicit enumeration and check equal conditional confidence, absolute source locations, invalid reads, threshold ties and the independent family recount.
