# Reading a headword and quoting its page

The [question design](protocol.md) fixed the split and comparisons before selection. [The source manifest](requests.json) fixes 128 Chinese and 96 English families for evaluation. The [training inputs](planes.json) hold out those families and the selected historical drawings. The reference book is an explicit resource in both conditions. A correct quotation can come from a book the language model has previously seen.

## Sharing the reader

The [question path](../../../equisymbol/visual_dialogue/columns.py) asks the reader to copy a single dictionary headword. Only a completed answer goes to the catalogue. The catalogue applies the existing Unicode compatibility, space and case normalization. A page can be absent or unprintable. The second operation receives two pictures and one fixed instruction about numbering, whatever the contents of the question. It can see the title on the page. The model receives no target length, row meaning, requested fields or title as text at either stage.

Start with the [same fixed visual backbone](../visual-dialogue/method.md). Use a single rank-32 residual on query, value, attention output and the downward feed-forward projection in each of the final ten layers. This adds 6,225,920 trainable numbers to the whole reader. The tied input and output weights, vision encoder and all original layers remain frozen.

For headwords, normalize over ordinary output paths and the two reserved endings. For a page with *m* distinct entries use the very same linear scores for the original single digit actions 0 through *m*, normalized only over those actions. Each positive action writes its original patch, which may have no character code. The next input is the address recovered by matching those pixels. An edited patch must be on that page to be read back as a row. Zero ends the answer. The downloadable stream retains pixels from the original page.

## Learning and checks

One pass has 1,024 updates. Shuffle 4,096 questions per pool in English and Chinese together with PCG64 seed 1200360. Take four questions from each pool, train both passes for each question, and include the end event. Average cross-entropy within each request, then give each of the 16 requests equal weight. The page request uses the correct page during training. Sort within each operation by decreasing padded length, round to a multiple of eight and split before exceeding 4,096 positions. This gives 3,072 batches with 8,148,736 padded positions and 48,998 supervised decisions. The [order function](../../../research/visual_library/learn.py) gives SHA-256 `73fcc2496e8b7eb0dd26169b9b9e472828b198a7233633df44c3ab198e079d6e` for the index lists. There is no second epoch.

Initialize the low-rank update with the same seed and a zero output factor. Use bfloat16 for the network, float32 trainable weights and AdamW moments, beta values 0.9 and 0.95, weight decay 0.01 and global gradient clipping at 1.0. Increase the learning rate linearly through update 64 to 0.0001, then decrease it with a cosine to 0.00001. Before fitting, use the largest batches to compare the full and split forward pass and check invariance of every question state to changing every subsequent teaching symbol. Repeat after one optimizer step on the most heavily padded update by total positions. Discard this step and verify a fresh initialization. Checkpoints every 128 updates serve only to recover from interruption.

## Measurement

Use the initial backbone and the final reader. Generate four questions at a time from each family. Finish the actual lookup and answer before showing the supplied page. Run each supplied condition afresh. At most 32 title decisions and ten row decisions are available in each run. Record the actual stops, scores for each legal page action, original glyph packets, phase times and whole-board counters. Recompute every local winner and every feedback address from the packets and the original page before joining the private answer key.

Follow the [paired decision](protocol.md) without selecting a model from the evaluation. In addition report the literal title, position-specific marks, requested drawings correct at their intended positions, responses in reverse order, changes across the two questions and complete answers on each individual question. A missing or wrong page loses credit on the end-to-end measure. The supplied controls isolate what the reader can do with a correct page in front of it. Unavailable or inconsistent releases cannot be graded.
