# Reading and drawing with 382,551 weights

[Question results](../../../evidence/stream-v1/pooled-reader/) · [Training and retention](../../../evidence/stream-v1/pooled-reader/training.md) · [Visual model](../../../equisymbol/pooled_reader.py) · [Inputs and supervision](../../../evidence/stream-v1/pooled-reader/learning.md)

The interval reader returns a contiguous run of source glyphs in response to a question. It can also predict covered pictures in a stream. Neither task requires Qwen at inference. The aligned, offset and fixed variants used projections of the [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) language model during training. The blocked variant withheld that gradient. The full training cost includes visual pretraining, reading labels and teacher computation.

## Read an article

From the repository root in the project Python environment, supply a question on the first line and a passage on the second. A Pillow image of a single column may replace the passage. An unlabeled visual stream from another step works as either input.

```python
from pathlib import Path
from equisymbol.answering import AnswerPipeline
from equisymbol.pooled_reader import Reader

folder = Path("models/glyph-stream/pooled-reader")
reader = Reader.load(
    folder / "aligned.safetensors", arm="aligned",
    checksum="1c5b482dae1d04d9a7e78ed2ca48b31651d81a739a86d1bea140c7258e4d0c9e",
)
model = AnswerPipeline(reader)
question, article = input(), input()
reply = model.read(question, article)
Path("evidence.png").write_bytes(reply.evidence.framed())
print(reply.spelling().text)
print(reply.locate(0))
```

The framed PNG preserves the cited glyphs and their boundaries even if the optional spelling is wrong. The automatic page camera is separate. Exposing existing marks and selecting locations with these weights does not load a conversational model. Check the selection before relying on the answer. There is no guarantee that the passage contains the answer.

## Predict covered positions

Use the earlier visual checkpoint for this purpose. Each of the four question-trained readers lost more than 18 percentage points on masked recovery and more than 20 points on visible recovery. The pretraining model reconstructed about 30% of the masked targets according to the spelling readout. It uses fixed grouping. Pass zero-based positions in the requested output order.

```python
drawing = Reader.load(
    folder / "pretrain.safetensors", arm="fixed",
    checksum="5d09e39f481cc88dbfc332e91a77bf986421a59248a71b398ba5d3acb713889f",
)
folio = model.prepare(article).working.blind().visual
replacement = drawing.complete(folio, [0])
Path("drawing.png").write_bytes(replacement.original.framed())
```

## Alternatives

Use the corresponding file stem as the arm for each question-trained checkpoint. The public files contain inference weights. Each file occupies 1,534,828 bytes. The project environment, visual input system and optional camera are additional dependencies.

| File | SHA-256 |
| --- | --- |
| [pretrain.safetensors](pretrain.safetensors) | `5d09e39f481cc88dbfc332e91a77bf986421a59248a71b398ba5d3acb713889f` |
| [blocked.safetensors](blocked.safetensors) | `f08863fcce32c3bccb4931396b54f5fc628633008232d8feaa275d9d6a6f0ad0` |
| [aligned.safetensors](aligned.safetensors) | `1c5b482dae1d04d9a7e78ed2ca48b31651d81a739a86d1bea140c7258e4d0c9e` |
| [offset.safetensors](offset.safetensors) | `0ac5919535c47239dc45534008556919701764b35fafd8b0856c092b613daae8` |
| [fixed.safetensors](fixed.safetensors) | `7a9e5496bb21041f6e1cc7c11acc862539f3b00e1f82392e9146bce471eae3a5` |


## An input you can inspect

These three questions use a [paragraph in the training report](../../../evidence/stream-v1/pooled-reader/preparation.md#what-the-teacher-supplied). The same code ran with typed input, an unlabeled glyph stream and a [framed picture](example/paragraph.png) read back as PNG bytes. The selected locations and output pictures agreed in all three runs for each question. Framing supplies cell boundaries. Reading an uncut scan is harder.

| Question | Actual selected pixels |
| --- | --- |
| [How many training examples did the teacher run cover?](example/question1.png) | ![87,966](example/answer1.png) |
| [Which graphics card was used?](example/question2.png) | ![signed-byte](example/answer2.png) |
| [How long did the projection loop take?](example/question3.png) | ![462.84 seconds](example/answer3.png) |

The second selection is wrong. The page says RTX 4090 D. The reader picked a description of the cache. These are three demonstrations chosen for inspection and cannot estimate general accuracy. Run `python -m research.pooled_reader.example` to check all nine calls against [the files and addresses](example/replay.json).
