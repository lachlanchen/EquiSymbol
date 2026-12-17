# Which answers inherit a prediction?

[Objective](protocol.md) · [Drawing combinations](../inline-reading/protocol.md) · [Transport code](../../../research/mark_transport/transport.py)

After a name becomes one sign, a short interval on the new page may correspond to more than the teacher's limit of 96 marks. In such an interval a zero probability under the transported teacher should contribute zero to the forward divergence. Treating it as a forbidden student answer would impose an additional constraint. The student uses all legal endpoints in its own normalizer. Its teacher loss sums over the support of the transported distribution.

Let \(n\) and \(m\) be the old and new lengths. For a new start \(u\), take the **last** old mark \(r_u\) that maps there. With zero-based inclusive endpoints and limit \(W=96\), define
\[
B(u)=f(\min(r_u+W-1,n-1)),\qquad D(u)=\min(u+W-1,m-1).
\]
No legal old interval with that image start can extend past \(B(u)\). Starting at \(r_u\) realizes every new end between \(u\) and \(B(u)\), since the map cannot skip a site. The new interval band adds exactly \(D(u)-B(u)\) endpoints on this row.

Before measuring this difference, count all starts on the **45,842** edited training pages, once per shared pair. Report old and new band sizes, the newly available part, the proportion of pages affected, the largest difference at a single start, and whether every transported gold address is covered. Check the count independently by enumerating all old intervals on the first two pairs of each training collection and by enumerating small monotone maps. A comparison with the first representative per fiber will count how many reachable intervals it discards. Do not alter the training law or its reader decisions. Use one core, at most 4 GiB and no swap. The count concerns exact mathematical support. Underflow can remove additional small terms in machine arithmetic.
