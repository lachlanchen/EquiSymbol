# What can a repeated piece of ink tell a writer?

[Starting weights](../glyph-composition/) · [Failure on reworded questions](../drawing-order/) · [Camera and access](../visual-subjects/)

A writer can put two drawings in reverse order even when it has recognized both. Continued training gave four correct replies to four new questions about just 12 of 128 illustrated articles. Predicting the future drawings in advance by their local orthogonal codes gave 12 too. Most of the names and readings survived. We now ask whether the reader can use the position and visual surroundings of a repeated group of marks. The intervention takes place before compression.

## A temporary visual alphabet

For every mark, consider each strip of 1, 2, 4 or 8 consecutive marks ending there. Include repeated and overlapping occurrences. Connect the endpoint to the earliest strictly preceding and latest strictly following endpoint of the identical strip when they exist. Identity compares dimensions and actual rectangular pixels. Relabelling the page by any one-to-one correspondence of the visible shapes leaves the links unchanged. Do this inside each request separately, over the full imaged stream. The temporary alphabet is discarded after constructing the links. It sends no character number to the neural network.

[DrQA](https://aclanthology.org/P17-1171/) gave its reader indicators of word matches with the question. [Engram](https://arxiv.org/abs/2601.07372) uses conditional memory indexed by short token groups. Here each group addresses an observation on the same page. Even an unfamiliar mark can move visual information along a link. Different prints can break a link. No external lexicon, question segmentation, stage recognition, inferred reading or task-specific instruction enters this layer.

## Matched test

Start both arms from the final Combined model. After the local mixing layer, project the features of each mark into 16 channels. Each link also carries a low-frequency coordinate of its remote endpoint relative to both ends of the input. Pass the eight messages, with their presence flags, through a learned update with a zero-initialized return to the original 128 channels. The update precedes the four-mark grouping and global attention of the original writer. The two runs differ only in what an active edge carries.

* Present transmits the local projected feature and the local position. Presence at each scale and in each direction is still visible.
* Linked transmits the remote feature and position. It learns which occurrences are relevant from the original reply loss.

Repeat the exact [rehearsal schedule](../drawing-order/protocol.md) and optical observations. Train the whole writer for eight passes, 26,976 AdamW updates and 8,218,648 active actions. Preserve the marginal loss, all available source occurrences, physical feedback, independent generation and stopping. Keep both final states. Compare both with the earlier ordinary Rehearse continuation. No choice of intermediate checkpoints.

## Answers and transfer

Freeze both arms on the same 6,144 requests each, then compare to the authenticated earlier observations using the same interpretation, family assignment and random draws. The principal endpoints are four correct answers to reworded questions in two languages and both directions per article, on ordinary and substituted pages separately. Require a positive lower 95% limit for Linked minus Present on both and separately report both against Rehearse. Use 10,000 bootstraps of whole families within the 37 development and 91 test articles and seeds 617351 and 617352. The families and question forms are reused, so this tests a mechanism on known failures. It cannot establish performance in a new population.

Keep all [previous replacement conditions](../drawing-order/protocol.md) for each new model including 80% individual replies, margins over the larger writer on every layout, split and wording, retention of dictionary and illustrated lookup, and complete replay before serving. Prefer Linked if both qualify and it wins the primary test. Otherwise prefer Present if both qualify. If neither qualifies keep the Book desk unchanged. Report both failures and successes. Historical explanation quality needs separate review.

Allow one RTX 4090 D, at most 19 GiB allocated on the device, 20 GiB host memory, one CPU thread, no swap and 90 minutes per GPU phase. Offline phases use one CPU, at most 8 GiB and no swap for 90 minutes each. Check edge construction, responses to renaming, interleaved batches, visible output recovery and zero-update predictions with fixtures. Require finite gradients and losses, complete update trials and a projection below 4,800 seconds per fit before launch. Fit and score serially. Keep the records and original book materials private.
