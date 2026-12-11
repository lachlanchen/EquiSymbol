# EquiSymbol Native Glyph LM

All neural parameters start from a seeded random initialization. The only inherited vocabulary asset is the 6,400-piece MiniMind2 tokenizer used to encode the available Chinese and English corpus. No teacher, external neural checkpoint, retrieval database or answer templates participate in decoding. The transformer, image projection, glyph input and ink prediction are trained together.

One RTX 4090 D trains a 512-wide eight-block causal transformer. A group distribution and a group-conditional distribution over 64 symbols define the probability of each token. A zero final hidden vector gives precisely 1/6400 to each possible symbol. A grayscale image is represented by learned patch projections in the same causal history as the prompt. A second output predicts the next token's small ink tile.

Each ten-update cycle contains six blocks of language pretraining, two real instruction/translation batches, one pictured reading batch and one numeric transcription batch. Traverse the 339,389,076-token corpus in permuted nonoverlapping blocks before repeating. Use existing training-only records from seven domains and the separately prepared Duan training examples. Cap at two complete corpus passes or seven active days. Keep the most recent optimizer state for restart. Save a portable early checkpoint and measure later checkpoints on the same fixed development panel.

Measure held next-token loss before training and at scheduled intervals, actual greedy transcription on strings excluded from numeric training, free text answers, and matched versus exchanged pictures. Character explanations and general dialogue are separate from digit transcription. A decrease in teacher-forced loss alone does not establish either ability. Keep the official test tokens closed until terminal evaluation.

The source set was prepared. The adapter fit was cancelled before its first optimizer update when the project switched to a fully independent backbone. The two-image training pairs are available to that model.
