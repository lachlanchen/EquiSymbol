# Reading a written translation

These details precede building the [translation course](training.md), locating screenshots or fitting either model. They supplement the [main protocol](protocol.md).

## Two averages

For normalized output and the Chinese post-edit, take Unicode NFKC and remove whitespace. Let h be the multiset overlap at a given character order, g the number of proposed runs and r the number in the post-edit. Use orders 1 through 6 for which g and r are both positive.

1. Apply the implementation rule from the training plan for decisions. Compute 5h/(4r+g) at each order and take their mean.
2. The earlier project also contains a different convention. In the [visual dialogue evaluation](../../../research/visual_dialogue/grade.py) the precision h/g and recall h/r are first averaged across orders and then combined. Report this, too, with the same normalization and sample. Show any change in the operational decision.

An empty reply gets zero under either convention. Compute paired differences using identical reference text and resampled document indices. A switched control uses the same method's output on the next different document, leaving the recipient's reference fixed. Count every cap and every empty or unavailable reply. We will separately count the preservation of digit sequences on rows where the source includes a digit and its digit runs appear unchanged, in order, in the post-edit. Exclude no row from the main score on that account.

## Inspecting the meaning

Before looking at the system identities or score tables, read a masked packet from the original pictures. Take up to 32 typeset sources and 16 screenshot sources, in ascending [segment rank](protocol.md), at most one per document, with the screenshot sample drawn first and excluded from the other set. Grade all three actual answers to each source. No selection by ease, success, script coverage, length of answer or termination. The English source is the publisher's segment. No target or alternate translation is displayed beside a proposed answer. Combine identical visible replies to the same source into one card. Shuffle cards with a fresh private key and commit the packet and key hashes before reading. Do not pool across sources. Retain missing responses for the denominator. A single bilingual model reading by the investigator is descriptive, subject to investigator expectations and unknown pretraining exposure. It cannot establish independent human agreement. Keep source wording, predictions, card keys and individual comments private.

* **Whole.** A usable Chinese translation preserves the main proposition and its important qualifications. Check participants, actions, relations, polarity, attribution, amounts, dates and names. Allow defensible translated names, common untranslated names and stylistic changes.
* **Partial.** Recognizable meaning survives but a substantive error, unsupported addition or omission requires repair.
* **Miss.** The main statement is absent or misleading, the output is unreadable, or no answer was given.

Only count a whole reply with an actual nonempty stop as a complete success. Keep partial, incorrect and capped cases visible as totals. Do not use these grades for model choice. Report errors even on a method that passes the numerical decision.

## From bitmap to next glyph

For each writer use the first 32 calibration rows. Replay the first generated mark through the same alphabet after replacing its image with the next ink address cyclically. Change only that bitmap, before it is read back. The subsequent suffix is free. Count the next-action changes and complete suffix changes separately. An initial stop leaves no mark to replace. Never apply this intervention in a scored production response. A changed suffix establishes sensitivity to ink. It does not establish a faithful translation.

Test the public application with a real benchmark sample under the same privacy rule and with the English reading group example from the earlier reader. Also try ordinary new requests containing times, amounts or names. Display the first good and bad examples when public wording permits, identifying their source. The source and both glyph layers have priority over the display string. Preserve the reading software for direct quotation.
