# Asking a question in pictures

[Evaluation](../../../evidence/stream-v1/answer-prediction/) · [Architecture](../../../equisymbol/answer_prediction.py) · [Training](../../../research/answer_prediction/)

Each checkpoint has 386,084 learned parameters. Predict uses the correct visual prediction objective. Direct learns from the interval loss and print consistency. Displaced assigns the representation targets to different places on the same page. Each file contains the entire interval reader including its thumbnail network. The full-page camera and the optional writing and spelling models are separate.

## Read from the repository root

Use the project's Python environment. The following example reads your own question and passage from standard input, one per line. The answer is a continuous strip of source ink. An unrecognized mark can be passed on even when no text spelling is available.

```python
from pathlib import Path
from equisymbol.answering import AnswerPipeline

model = AnswerPipeline.load(
    Path("models/glyph-stream/answer-prediction/predict.safetensors"),
    arm="predict",
    checksum="36df130d6e6f31c86ca41fb332706f25a4daee1fcbaa06f3e7c7c2d716905460",
    device="cpu",
)
question, passage = input(), input()
answer = model.read(question, passage)
Path("answer.png").write_bytes(answer.evidence.framed())
print(answer.spelling().text)
print(answer.locate(0))
```

Pass a Pillow image as the second argument to read a single-column page through the earlier automatic line reader. To use an existing visual stream directly, pass its Folio. A framed image contains cell boundaries and works as input to another request. Only the quoted pictures are measurements from the source.

Use up to 960 cells for the question and passage together. Output spans have one to 96 cells. The reader must select an interval, even when no answer exists. It cannot give a reliable abstention, translate the answer or combine facts from several places. Check the returned evidence against the document. Results for other scripts and layouts require their own evaluation.

Training used SQuAD, CMRC and DRCD training data with repeated presentations and two printings of the Chinese passages. See the [source protocol](../../../evidence/stream-v1/page-encoder/glance/parallel/inputs.md) for the original collections and the [training curves](../../../evidence/stream-v1/answer-prediction/curves/) for all conditions.

The optional [18,870-weight camera](../../../evidence/stream-v1/answer-prediction/anchors/) uses a question as a temporary alphabet. On 512 questions it located 29 answers, against 88 here with the ordinary camera. The example there accepts a raw page and a typed question.
