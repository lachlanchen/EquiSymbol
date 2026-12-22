# A visual reader for Chinese idioms

A four-character gap sits between two runs of printed Chinese. The model reads the line, locates four hollow squares and supplies four drawings. An optional list of expressions makes it a multiple-choice reader. This is an 18,170,177-parameter CPU release for completion, distinct from the 8B backbones used for broader tasks.

From a source checkout with the [visual reading software](../../../evidence/stream-v1/surprising-ink/) installed, run the following from the repository root. Leave each destination directory absent for a fresh export.

```sh
python -m equisymbol.write_phrase --model models/glyph-stream/writing-phrases \
  --image evidence/stream-v1/writing-phrases/examples/05/clean.png --out bicycle
python -m equisymbol.write_phrase --model models/glyph-stream/writing-phrases \
  --text "做人要□□□□，说到做到。" --out promise
```

[![Complete line about cycling to work](../../../evidence/stream-v1/writing-phrases/examples/05/photo/free/answer.png)](../../../evidence/stream-v1/writing-phrases/examples/05/photo/free/answer.eqg)

The first command gives 一举两得. The phrase describes two benefits of cycling to work. The second command gives 集思广益, pooling ideas, for a sentence about keeping a promise. That is a mistake. Supplying `--choices 言而有信 纸上谈兵 东张西望` changes this answer to 言而有信. Use the choice mode only when a list is part of the question.

A result includes `answer.png`, `answer.eqg`, the source and alternative glyphs, and `reading.json`. Replace the input switch with `--tokens ids.json` for the native token file or `--glyphs source.eqg` for ordered marks. The reader also accepts framed or ordinary square print, with a narrow range of typefaces and cell heights near 28 pixels. Keep the gap visible. Four adjacent hollow squares identify it automatically, or use a one-based `--slot` to select an existing run. The separate `--single` test uses the character head. Arbitrary page layouts, cursive and unconstrained photographs are outside its measured use.

## Contents

* [Reader weights](writer.safetensors) contain a 17,914,496-parameter context model, a shared 255,296-parameter phrase encoder and a 385-parameter gate. All weights are float32. The ordinary reader does not use a pretrained commercial assistant or a remote service.
* [Printed inventory](training/book.npz) holds 3,847 distinct four-character forms drawn from the training edition. It has no training sentences, individual question IDs, answer assignments, frequencies or evaluation records. Its directory name follows the training program. Keep the shared [optical atlas](../surprising-ink/atlas.npz) installed in the repository.
* [Weights and file checks](../../../evidence/stream-v1/writing-phrases/portable.json) bind the same predictions, probabilities and recovered images as the original experiment. No comparison classifier is included in this product. Its 72,687,492-byte weights, the 6,883,680-byte inventory and the 3,576,725-byte atlas exclude runtime libraries and fonts.

On Development sans, the model wrote 3,059 exact answers among 23,011 gaps. With ten alternatives for each blank, it chose 12,802 correct answers. The [full comparison](../../../evidence/stream-v1/writing-phrases/) includes both typefaces, the outside-domain set, a higher-scoring conventional classifier, the original [ChID](https://aclanthology.org/P19-1075/) sources and the complete demonstration sample. Use it to inspect or rank completions. It is unreliable as an automatic editor.
