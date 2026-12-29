# How much can a printed subject change a page ranking?

A long question need not begin with its subject. The [column reader](../book-history/) proposes
locations on the pictured question. Pooling their possible readings gives weights $q_c$
for the subject. We retain uncertainty about unreadable marks. Removing that uncertainty by
normalizing the weights to sum to one would give a faint mark as much influence as a clear one.

The page has a distribution $p_c$ from its photographed column and an independent source
of evidence, the number of single marks and adjacent pairs it shares with the question,
weighted by the [directory](../reading-paths/). We give the prose a weight of $1/r$,
where $r$ is one plus the number of columns with a better prose score.

Consider a shared subject chosen uniformly from $L$ letters. With conditionally independent
readings, the ratio of the joint likelihood to the independent likelihood is
$L\sum_c q_c p_c$. Each posterior already contains the letter prior, so one factor of
the prior cancels. A missing reading can also be given its own state with zero overlap.
Mix the shared-subject and independent cases equally, then multiply by the prose weight.
Dropping the common factor of two gives

$$
J = \frac{1+L\sum_c q_c p_c}{r}.
$$

This is a design assumption. Neither the reciprocal rank nor these optical probabilities have
been calibrated for page relevance. If the total readable weight is $m$, even complete
agreement cannot win against a rival whose rank is better by a factor of $1+Lm$ or more.

## What the certificate covers

The [two-sided optical bounds](../book-history/bounds.md) bound the dot product on every
column. The [runtime](../../../equisymbol/document_eye/inquiry.py) puts all overlaps on one
integer scale. For the best lower bound to win, it must strictly exceed every other upper
bound after the prose adjustment. Cross multiplication makes this test exact even on a
binary64 tie. With arbitrary independent values in the intervals the test is necessary too.
The unfavorable completion lowers the proposed page and raises all its rivals. Real omitted
probabilities also obey normalization, which may rule out that completion.

[Lean](../../../research/formal/HistoryInquiry.lean) checks both implications, the prior and
mixture identities, integer conversion, reversal threshold and maximum reach. The [kernel
receipt](kernel.json) lists all nine declarations. These results concern the scoring rule.
A certified page can be the wrong page. Its drawing boxes and the fact written from its pixels
are separate empirical outcomes under the [evaluation plan](protocol.md).
