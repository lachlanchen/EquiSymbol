# Will continuous printed lines recover the precision of a small scalar reader?

A [character reader without a prototype table](../design.md) recovered 1,717,785 of 1,737,993 covered positions on isolated tiles, below its prespecified 99% threshold. There were [16,699 losses](../ambiguity.json) on visible positions with unique images, 14,989 of them on characters occurring at least 1,000 times in training passages. Reading lowercase l as the vertical bar alone cost 3,719 positions. Only 16 of 192 English questions were correct on noisy continuous print. A [larger reader](../../crops/) had responded well to training on neighbours' ink.

### Change

Continue the terminal three-digit model on the previously frozen [printed line schedule](../../crops/print-replay.json). No additional parameters. Keep all 7,986 updates with the original mix of training windows, separate character images and isolated presentations. Use the original exposure order and rates of that adaptation. Minimize summed digit cross entropy per supervised cell with padding masked. Only the 384 shared image features enter. Reserve the validation and transfer pages. Neither per-epoch selection nor correction of specific confusion pairs is allowed. Preserve the whole terminal model including all failures.

### Decisions

Repeat the entire [physical and language evaluation](../design.md). Further require a decrease in total character edits on both clean and noisy automatic cuts for both languages relative to the unadapted scalar readout. Require both-correct article counts on each of those same four conditions no more than three below the published adapted four-table reader (17 and 20 English, 5 and 5 Chinese for clean and noisy). Compare paired changes in both-correct articles, translation chrF2 and physical errors. Resample original units within each task and language, 10,000 paired draws. Use the previous full reading/translation thresholds unchanged, including covered accuracy at least 99% and fewer reader values than the four-table model. These are engineering thresholds on reused material. A pass admits optional use pending an independent test. A failure leaves the current reader in place. In either case measure residual paired losses before any new proposal.

Use one 4090 D, two host cores, at most 21 GiB allocated and 20 GiB host RAM, no swap. Bound training and development at 90 minutes each and reply generation at three hours. One CPU with 5 GiB per verification. Preserve the previous model, its predictions and receipts.
