# Do the questions about one page belong together?

[Binary classifier](../question-policy/) · [Single cutoff](../reading-prior/) · [Shared runs of glyphs](../shared-phrases/) · [Answer replay](../conditional-reading/switches.md)

In the earlier test, deciding when to use conversational memory from the question alone cost 4.85 word F1 points on QuAC relative to specifying the reader. A stricter cutoff protected QuAC but cost 4.17 points on CoQA. In both cases the model could switch styles of evidence retrieval implicitly at every turn. If each of five questions is compatible with a different kind of document, are all five compatible with **one** kind of document?

## A latent source that persists

Train the same visual question classifier, splitting its evidence class into three groups. Use four output coordinates in order for CoQA stories, independent queries (SQuAD and DuReader), QuAC articles and CJRC cases. The latter three use Joint and the first uses Motion. These are labels of the teaching materials. The model receives only the current question's visual addresses in their original order, including punctuation and unknown marks. It has no access to the collection name, question number, page, expected answer, length of the conversation, earlier decisions or reader outputs. The answer networks continue to read the page.

Keep the same training data order and schedule as the binary model. Use the same initializer and seed for every shared layer, the same 256,493 training queries in each of six passes, binary task weights, batch order, learning rates, optimizer, dropout and gradient clipping. Replace the last scalar with four logits and use weighted four-way cross entropy. Keep the terminal state. Check a separate reload and report accuracy on the 13,490 reserved training queries. No adjustment of the operating point.

Let $b_{it}$ be the exponential of logit $i$ minus the story logit on question $t$. Set $w_i$ to the fraction of Joint training queries belonging to group $i$. Start with odds one and equal prior probabilities for the two readers.

* **Persistent.** Form the odds for Joint against Motion after $T$ questions as $\sum_i w_i \prod_{t=1}^T(b_{it}/w_i)$. Predict Motion only below one.
* **Independent.** Use the identical head and all the same questions but choose the Joint group afresh before each question. The odds become $\prod_{t=1}^T \sum_i b_{it}$. The two predictions must agree at the first question. Compute both in log space.
* **Displaced.** Reassign question evidence between documents using the same deterministic cycle, including its last-position rule, before applying the persistent calculation. Also retain the original binary selector, both fixed modes and the task-supplied decision.

The rule is exact for calibrated source probabilities and conditionally independent questions drawn from one persistent source. Each can fail in a conversation. We test prediction rather than assuming calibration. Use precisely the previous reset and failure conventions for accumulated evidence and motion memory. Reconstruct both odds independently. Seal all choices before accessing the archived answer scores for this replay.

## Readings and decision

Keep all 10,379 questions on the earlier QuAC, CJRC and CoQA development panels. The 76 input failures score zero. Authenticate each question register and the three possible native answers under the memory rule. Reuse the fixed response measurements. These are known development sets, not independent confirmation. Publish aggregates and checks, keep case material private. Compare question-weighted word F1 within each collection, the mean over the three equally weighted collections, first and later questions, decision errors and the cost of entering Motion without history. Use the previous 10,000 paired title, heading and story resamples, seed 30270108, two-sided percentile 95% intervals. Preserve the recovered scores from the earlier selector before computing any contrast.

For further application testing require a positive lower limit against both displacement and the original binary rule on the equal-collection mean, every paired lower limit against specifying the task above minus three points, QuAC and CoQA above 40 and CJRC above 55. Attribute a gain specifically to persistence only with a positive lower limit against Independent. If eligible, also verify both waypoints of a mode change in a local run before offering the extra option. Keep the explicit readers in every case.

One GPU fit at most 23 GiB allocated on one 4090 D and 16 GiB of host RAM. CPU stages at most 9 GiB. One CPU, zero swap, a maximum of 90 minutes per stage and at most one GiB of additional persistent data.
