# Learning when a sequence of drawings is complete

[Evaluation plan](protocol.md) · [Frozen enrollment](sources.json) · [Training data for the earlier reader](../visual-library/requests.json)

### Inputs

There are 128 fresh families. The distribution of three, four, five and six historical pieces is 56, 25, 27 and 20. Each has other visible information. For the supplied-page controls delete one interior drawing chosen by a digest of the title rank, or all drawings. Move the first row to the bottom for the rearrangement test. Turn off caption printing for the hidden-label control. For each intervention redraw row numbers. All four questions about a character use exactly these same photographs. Keep the typeset names of script categories out of the questions. The prompts include short requests such as “山字的演变” and questions in reverse order. These patterns are authored. A quoted image is attributed to its catalogue record.

### Fitting

Start both learners with the terminal [reference-reader update](../visual-library/method.md). Reuse one earlier pictured question per original family, selected by hashing the rank. Add two photographs per original training character. One asks for the entire history and the other goes in reverse. Choose which comes first and which language comes first by two independent hashes. On the first use the original arrangement. On the second shuffle the rows. The control shows every row both times. For the intervention remove a nonempty subset of the historical labels **and their payloads** on the second photograph. Pick a count uniformly by hash modulo the number of illustrated stages, then remove the first such rows in a separate hash ranking. Every page retains at least one other field. Score an empty target using only the end action.

Use the original training procedure with a new data order. At each of 1,024 updates take four new questions, two earlier Chinese character questions and two earlier English headword questions. Each produces both a title pass and a local writing pass. Shuffle each list with PCG64(1200367) and traverse once. Group within an operation by decreasing prompt plus answer length. Use no more than 4,096 padded places in a microbatch. Retain the original request-mean cross entropy, normalized within each title and answer including stop. Continue the same rank-32 weights in the final ten blocks. Reset the AdamW moments and use the reference schedule with 64 warmup steps and a peak learning rate of 0.0001. Use only the terminal parameters.

### Measurement

A shortened page has new row addresses. Compare payloads at full resolution in the issued order, with end checked separately. Under hidden labels keep the original answer. When the lookup is wrong, the system can still open a different page. Record every such return, and keep it a miss for the full procedure. Run the original questions with original page order and their archived scoring definition. For uncertainty, resample families, retaining both languages, directions and all page versions. Report masked decisions, valid stops and conditional coverage as diagnostics. Keep the full denominators for all decisions.

This test isolates learning from missing rows when the source is a rendered collection. Moving the first row changes the addresses of every historical mark. Removing a stage changes both the requested length and the remaining addresses. Neither intervention tests recognition of an uncatalogued object in a raw excavation photograph. The separate [page experiment](../scan-alphabet/protocol.md) covers uncut scans.
