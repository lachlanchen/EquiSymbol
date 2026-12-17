# The reader that supplies the training signal

[Design](protocol.md) · [Matched controls](../visual-phrases/training.md) · [Training record](deep.json) · [Input checks](requests.json)

Deep reads a question and a passage as streams of marks. Twelve contextual layers produce a distribution over pairs of positions. This training signal comes from the same visual reader trained on annotated passages. Neither Qwen replies nor the evaluation questions enter the target distribution.

All three traversals used 335,002 questions and 75,826,913 visual runs each. Each traversal gave double weight to 44,331 questions. Among 45,842 pairs of questions about the same article, Deep found both positions on 13,869, 19,507 and 22,076 pairs during training. These counts are taken as the weights change. They say little about transfer to new articles.

The 32,388 updates and export took 928.1 s on one RTX 4090 D. Peak allocation was 8,831,173,632 device bytes. The whole board drew 268.79 kJ between counter reads. Host swap stayed at zero. The exported reader occupies 90,119,408 bytes and has 21,739,748 floating point entries and 3,145,728 one-byte assignments. These counts exclude the common input and output components. With those components the system has 31,165,916 entries. The export reproduced the original scores exactly on 32 requests in CPU float32.

In each short model, eight layers fade out during training. The remaining four layers must predict evidence without querying Deep at inference. The original six-layer reader remains the comparison for the complete system.
