# Compression and visual equality

The first check stopped before reading any answer key. It required each file to have identical compressed bytes after decoding and encoding again. The initial input had the recorded SHA-256, 131,417 bytes, and 485 marks. Its second encoding was 134,660 bytes. The decoded glyphs were equal. The reading layer was byte-identical.

We retained that [check](../../../research/ordinary_work/score.py), exit and original files. The [replay](../../../research/ordinary_work/readback.py) compares the SHA-256 of every archived packet to the original submitted record. It compares both decoded layers at every position. For each track it requires identical headers, full code words, distinct image order, dimensions and uncompressed RGBA bytes in every object, allowing only differences in the compressed representation. It records how often those differences occur. The original file hashes still decide agreement with previous work.

The failure log has SHA-256 `e2cfb16b0a4cd66e1c05a8b498ddccb8cfb5f5f2d9b066f7102df48768941318`. The [original predictions](emit.json) preceded this change. We kept the same vote verifier, numerical grading functions, keys, selection and sampling rule. Neither the model nor its output ran again.
