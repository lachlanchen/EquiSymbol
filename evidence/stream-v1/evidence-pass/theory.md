# When a reader should withhold a quotation

The reader chooses a span of the page. Let the probability of each valid span conditional on support be *p*, and let *t* be the other head's support logit. Give the empty outcome mass 1/(1+exp *t*) and give each span mass *p* exp *t*/(1+exp *t*). These masses sum to one. A positive factor common to every span preserves their entire order, including ties. Consequently the new head can withhold a proposed answer but cannot move either boundary to another character.

The most likely span defeats the empty outcome precisely when *t* + log max *p* > 0. If *t* is log 1.5 and the best span has conditional probability 0.4, the total mass of all spans is 0.6. The best single span gets 0.24, below the empty outcome at 0.4. On a page with many ways to quote the same fact, whole-outcome MAP can withhold an answer even when the evidence favors the page. Its behavior can therefore differ from screening on *t* alone.

The registered policy instead protects performance on correct calibration answers. In a language with *n* such answers, sort their scores in increasing order, keeping ties, and set *k* = floor(8*n*/100). With zero-based indexing a cutoff preserves at least 92% exactly when it does not exceed score *k*. This follows by counting scores **strictly** below the cutoff, since equality releases the span. The smaller of the English and Chinese limits is the largest common cutoff satisfying both constraints. This proof concerns the calibration observations only.

For one pair of questions about the same page, a common threshold can release the correct span and suppress the unsupported one exactly when the correct span has the larger score. This is necessary for a set of pairs, and insufficient. With scores 2 versus 1 on one page and 4 versus 3 on a second, both orders are correct. No threshold can retain 2 and reject 3.

[Eight Lean statements](../../../research/formal/EvidencePass.lean) · [Kernel and axiom record](kernel.json) · [Operating rules](../../../research/evidence_pass/actions.py) · [Parameterization and loss](../../../equisymbol/evidence_pass/model.py)

The formal results concern real probabilities and finite order statistics. The Python tests also cover equality at a repeated cutoff, an unsuccessful input, direct comparisons with whole-outcome MAP, unchanged boundaries after updates, and an independent recount of paired intervals.
