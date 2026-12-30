# Which losses can a better language model repair?

Every exact physical answer on a screen needs a legal interval with two properties. Its proposed ink must reproduce one annotated answer and its original boxes must cover the corresponding place. A perfect language model cannot create a missing interval. Before the [screen trial](protocol.md) we specify an exact post-scoring diagnostic to separate these causes. The model never gets this information.

For each original Region and Stream reading, both displays, both turns, keep the measured source boxes, their proposed marks and the actual window policy. Preserve unreturned cases as a separate failure. Use all annotations, ignoring a location only if the original text does not match its published offset. Count the questions for which the following sets are nonempty, always over all enrolled questions.

* A legal quotation can locate a matching reference under the 80% coverage and precision conditions. Its proposed wording can be arbitrary.
* The same legal quotation can also supply the exact normalized answer assigned to that location. Unknown marks within that quotation disallow exact wording.
* The actual selected action supplies both.

Partition losses in this order. No observed answer, no valid annotation positions, no legal physical location, no matching transcription at a valid location, and incorrect choice among the available actions. The last group includes learned answers. The upper bound concerns quotations only. It does not determine whether the document is unambiguous or an answer means the same thing. Show first and second questions separately, both displays and both sources. No change to deployment criteria.

## Recovering every eligible endpoint

Let $n>0$ be the number of nonspace character centres in one reference occurrence. Collapse overlap by set union. At each start, write $t(r)$ for its distinct enclosed reference centres and $f(r)$ for all other enclosed nonspace centres through the exclusive end $r$. Both functions are nondecreasing even when the boxes overlap, run backwards or span several lines. Precision itself need not be monotone.

For each integer $b$ in

$$
 \left\lfloor\frac{\lceil4n/5\rceil}{4}\right\rfloor
 \leq b\leq \left\lfloor\frac n4\right\rfloor,
$$

find the first endpoint with $t(r)\geq\max(\lceil4n/5\rceil,4b)$ and the last one with $f(r)\leq b$. Take their closed interval, empty if either bound is unavailable or they cross. The union recovers precisely the allowed endpoints. To see completeness, use $b=\lfloor t(r)/4\rfloor$ for a valid endpoint. Intersect that union with the actual available quoted lengths (at most 96 marks) and check the normalized words only inside it. A change of pointer policy alone cannot improve a quotation on a page with no such interval.

Check the result a second way by enumerating all legal spans, taking a bit-set union at each extension, testing the original ratios and comparing the entire set of eligible intervals. Cross-check target occurrence, length, same-reference exact wording and actual decisions. Time both searches and report the work of testing candidate transcriptions separately. The Lean statement covers the interval characterization. Compare the implementation against enumeration even on overlapping boxes and ties. No new inference or fitting. Use one CPU, 11 GiB of RAM, zero swap, at most 230 minutes and the [same storage budget](protocol.md). Keep all text and case details private.
