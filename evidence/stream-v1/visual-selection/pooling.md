# A second decoder for repeated visual answers

[Primary decision](learning.md) · [Answers as contiguous parts of the page](design.md)

Repeated answers make the distinction between a location and a surface practical. There are 41,195 training presentations with more than one correct interval. The all-print evaluation face produced 2,684 distinct pictures for 2,695 characters. Two different strings can also look identical at this resolution. The Latin and Cyrillic capital forms U+0042 and U+0412 are one example. These counts come from [training replay](training-replay.json) and the [source-only images](surfaces.json). No reader has been fitted to this schedule yet.

### Decision rule

Leave the primary maximum-logit interval rule unchanged. Collect a separate result for the joint arm from probabilities saved during the same pass over every question in all three article displays and all the title questions. The second decoder asks which specific sequence of rectangles has greatest probability. Combine two intervals precisely when their ordered dimensions and all unmodified pixel channels agree. A global alphabet number, Unicode normalization or a visual match threshold cannot merge different shapes.

For an interval $i$ write $p_i$ for the actual nonnegative float32 probability and $v_i$ for the emitted image sequence. For a sequence $v$ let $m(v)$ be its multiplicity and let $c(v)$ be the smallest page frequency of any single glyph in it. For any fixed offset inside $v$, distinct occurrences give distinct positions of that glyph, even when intervals overlap. Thus $m(v)\le c(v)$. For the best single interval mass $b$, retain the intervals satisfying

$$p_i c(v_i)\ge b.$$

For every sequence whose total mass reaches $b$, the largest contributing interval must be retained. In particular the winning sequence is represented. Include **every** occurrence in its sum, even a contributor that did not pass the threshold. A strict filter would risk losing a tie. For a group of retained intervals, sum the probability numbers exactly as dyadic rationals. Use the same page, weight file, legality band, likelihood and original pixels. Float32 probabilities need not sum to exactly one. A single common renormalization would preserve the order.

When the first decoder's sequence ties for the highest total, retain that decision. Otherwise prefer a group with the largest individual member, then its earliest maximal address by start and length. Return an actual maximal contributor from the chosen group and its original EquiSymbol packet. No recoding or re-ranking by text.

### Measurement and cost

Independently compare the shortlist to enumerating and pooling every legal interval by exact surface. Check maximal sets, selected addresses, integer masses, transported answer bytes and ties in all cases. Count all intervals, qualifying intervals, distinct candidates and addresses actually summed. Time both reductions separately and report the full model costs elsewhere. Count data transfer and the storage for the diagnostic score trace separately. A shortcut in the reduction need not change the cost of producing the logits.

Before the first held label join, freeze the secondary outputs and verify their equivalence to the full grouped decision. Score the same exact and normalization criteria as for the primary trial. Report gains, losses and paired family intervals on the new mixed questions by language, including both-answers success, using the original random seed. Report the other displays, reused articles, titles and physical collisions descriptively. Keep the original decision as the public default unless both new paired lower limits exceed zero. A change only among ties for the printed surface cannot count as an exact visual gain. None of these results substitutes for the primary comparison of the learned input representations.

One GPU for the original fit or the common forward pass. The two independent reductions and score join use one CPU each, serially, up to 5 GiB RAM, zero swap and two hours per process. No additional inference to choose between them.
