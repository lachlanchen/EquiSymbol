# If the first reply changes, which answer appears next?

[Main question](protocol.md) · [Source counts](population.json) · [Earlier reasoning about two replies](../answer-bridge/law.md)

A wrong answer after an exchange could be a failure to read the new question. A stronger observation would be that the answer changes to the other passage's fact. The paired design already supplies all four measurements. We can distinguish them without new model calls.

This additional diagnostic was designed after the source count, before development generation. It will use the accepted 96 pairs on the primary 2Wiki panel and their typed counterparts. The roster contained 150 of 192 exact connecting names in the relevant second paragraphs. In 42 cases the exact literal string did not occur there. We know the split and the distribution of the question types. These checks are descriptive and have no effect on training or selection.

## Crossing the two questions and the two outputs

Keep the same second page. There are two original questions. For each, consider its own first reply followed by the other first reply in its place. Score the resulting answers against **both** final facts, which are distinct after normalization. Verify the two question packets at each position using their real strips, the same recorded question, the same page, and the actual donor packet. Count refusals, failed transfers and replies matching neither answer. A donor match describes a response to changing the input. It is an error against the original question.

Report the following counts for the initial and trained readers. Report the 95% paired percentile interval for their difference in the strictest row over 10,000 resamples of the 96 entire pairs with PCG64 seed 30270425. Do not optimize or select on this interval.

* Among all individual questions count exact answers before exchange, exact answers that survive exchange and changes from exact to the donor's final fact. Separately show first-reply hits, changes in the packet, and changes where both second calls took place. Report exact response to the donor among complete transfers including those where the ordinary answer was wrong.
* Count pairs with (i) both first facts correct, (ii) both ordinary final facts correct, (iii) all four final responses following whichever intermediate strip arrived, (iv) all four final responses following the question irrespective of that strip, and (v) both first facts correct **and** all four final responses following the strip. The last count is the strictest. Eligible wrong first replies are retained in (iii). Keep all 96 pairs in the denominator.
* Break down individual questions by literal repetition of the connecting name in its correct second paragraph, by whether it occurs anywhere on the shared page, by the publisher's question type and by the correct paragraph's position. Recover the separate paragraphs from the original supporting indices. Show the initial, carried, exchanged and direct counts. These are overlapping descriptions. Exact recurrence can miss a short form or a spelling variant.

## What can the inserted marks convey?

Consider a fixed second page and a fixed original question where both second calls took place. Pick one of the two actual first replies with a fair coin, independently on each presentation. The reader is deterministic and has no other memory from the first page. If the resulting packets differ then one observed output is sufficient to recover that coin given the two possibilities. If they agree the output tells us nothing about the coin. Consequently the mean information in bits about the intervention is exactly the fraction of such questions that give different final packets. Treat a decline as one distinguished outcome. Report the denominator and the corresponding number of changed outcomes. No bit claim applies to blocked calls. This is a two-input experiment. It gives no estimate of the channel capacity in general.

The same calculation holds when the observer sees just whether the output matches final fact A, final fact B or neither. A deterministic projection can only reduce the number of changes. A switch from one correct fact to the other is a lower bound on those coarse changes. Require these inequalities on all complete transfers. A reader that ignores the question on the second page might still follow the name perfectly in these pairs, where both final relations coincide. Following the strip by itself cannot establish question understanding.

One CPU core, at most 11 GiB and no process swap, 45 minutes. Check the completed independent score and its inputs before opening responses. Publish aggregate numbers and hashes only. No new fit or use of test data.
