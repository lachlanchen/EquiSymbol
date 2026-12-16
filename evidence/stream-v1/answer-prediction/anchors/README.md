# Can the question supply the alphabet?

A page often repeats some of the shapes in its question. An 18,870-weight camera detects marks and spaces on the page and compares them to the pictures in the question. On a match it gives the reader a copy of the question glyph. The returned evidence always comes from the original page. Neither a named character nor a complete alphabet is required at inference.

[Camera design](learning.md) · [Measurement plan](protocol.md) · [Source geometry](geometry.md) · [All counts](result.json) · [GPU timing](cost.json)

## What improved?

We used the [same 256 documents](../transfer/) and the same fitted Predict reader for the first five rows below. Each column of questions has 128 requests about 64 printed pages. Credit requires exactly the ink-bearing positions of a valid occurrence. The final column counts pages on which both questions succeeded. The two questions have distinct answers.

| Page input | English news | English reviews | Chinese news | Chinese reviews | All / 512 | Both / 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local crops alone | 0 | 0 | 0 | 2 | 2 | 0 |
| Match to the other question | 11 | 4 | 0 | 3 | 18 | 2 |
| Match to the actual question | 17 | 10 | 0 | 2 | 29 | 2 |
| Remove question from both paths | 0 | 1 | 0 | 2 | 3 | 0 |
| Earlier camera with Predict | 45 | 27 | 11 | 5 | 88 | 12 |
| Earlier camera with Pages | 72 | 51 | 12 | 5 | 140 | 31 |

Keeping the question in the reader and changing only the links raised recovery by 5.27 percentage points over crops alone (95% interval 3.32 to 7.42), and by 2.15 points over links to the other question (0.39 to 3.91). Resampling kept the two answers on a page together. The advantage over the exchanged question came from the English collections. The camera made 93,296 English mark links whose boxes contained one printed centre. Of these, 89,426 shared the correct picture. The corresponding Chinese count was 2,040 of 2,348. Repeated marks count each time. Spaces and indeterminate links are separate in the [ledger](result.json).

## Why keep the earlier camera?

A valid answer could be covered by at least one legal sequence of crops on 475 of 512 questions. Only 29 were actually selected. The new camera lost 11.52 points to the earlier one with the same reader (95% interval 8.20 to 15.04). Locating a sequence of marks that could express an answer is much easier than interpreting the question and choosing that sequence.

| From raw page through returned ink | Learned weights | GPU median | GPU 95th percentile | Seconds for 192 calls |
| --- | ---: | ---: | ---: | ---: |
| Small camera with Predict | 404,954 | 30.57 ms | 58.91 ms | 6.62 |
| Earlier camera with Predict | 633,304 | 35.15 ms | 64.23 ms | 7.36 |
| Earlier camera with Pages | 40,813,398 | 44.79 ms | 71.37 ms | 9.01 |

The first eight documents in each collection supplied 64 questions. We alternated the models over three passes on one RTX 4090 D and timed each request from a question strip and page PNG to selected evidence, without caching the page. All 576 replies matched the saved evidence. A 100.79-fold reduction in learned weights accompanied a 1.36-fold reduction in total time against Pages and 111 fewer correct answers. This comparison fails the accuracy requirement.

## Try the experimental reader

Run from the project root with a single-column page in `page.png`. Training used 11,550 updates over 14 traversals and the [saved camera](camera.safetensors) occupies 83,368 bytes. The reader weights are separate. The ordinary [reader interface](../../../../models/glyph-stream/answer-prediction/) continues to use the earlier camera.

```python
from pathlib import Path
from equisymbol.anchor_reader import AnchorReader

reader = AnchorReader.load(
    Path("models/glyph-stream/answer-prediction/predict.safetensors"),
    Path("evidence/stream-v1/answer-prediction/anchors/camera.safetensors"),
    reader_sha256="36df130d6e6f31c86ca41fb332706f25a4daee1fcbaa06f3e7c7c2d716905460",
    camera_sha256="1f54ec62b4667b8604c14b5a1a02649c9e3a595ef25d1adec7f4fd4be7fc6a07",
    device="cpu",
)
page = reader.scan(Path("page.png").read_bytes())
answer = reader.read(input(), page)
Path("answer.png").write_bytes(answer.evidence.framed())
```

The same scan can serve more than one question. Each call recomputes the links. The model selects a span even if the question has no answer. Treat the output as a proposed quotation for inspection.
