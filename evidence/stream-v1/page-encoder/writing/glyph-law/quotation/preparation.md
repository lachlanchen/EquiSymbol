# Selecting the training questions

The [signed compilation](material.json) covers 8,926 distinct training questions. We retained 1,024 question pairs for each combination of language and paragraph layout. The additional repeated-answer exercise provided 699 Chinese and 1,024 English items. Each group cleared the [registered minimum](protocol.md). Each pass contains 26,299 supervised decisions with 29,415 eligible intervals. We keep all the intervals for a given decision.

We assigned 8,192 source pictures to paired questions. Three prospective pictures duplicated reserved ink and were skipped. The compiled pages and their source ledger are private. The record gives digests for both.

The first compilation wrote both files and failed when one field name was used twice while constructing the receipt. We renamed the group-count field to `groups` and retained `sources` for the source digest. The original program had digest `32c45f9972011d10c9854c17f267366ff9be6b8850235e5efc81db7150af82a6`. A second compilation reproduced both files byte for byte. The two one-core processes consumed 9.743 and 9.138 CPU seconds including startup. Neither used swap or ran an optimizer.
