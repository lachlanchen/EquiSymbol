# Illustrated questions on a CPU

Install the [local reader dependencies](../../../docs/language.md) and run from the root of this checkout. The illustrated reader needs the optical assets and reference book. It does not load the 8B checkpoint.

```bash
python -m equisymbol.point_and_read --question '请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。' --out horse
```

Use a new output directory each time. Replace the question option with `--image question.png`, `--glyphs question.eqg` or `--ids` followed by native token IDs. Typed text and decoded IDs are printed before reading. Look at `reply.json`, `question.png`, and when available `reference.png`, `answer.png` and `answer.eqg`. The last file contains the returned drawings.

The location reader and list reader share an encoder. Eight passes over synthetic English and Chinese questions supervise a point and a sequence of optical labels. The model looks up the subject in a fixed book of 1,628 characters. The pointer can land on an instruction word, especially with unfamiliar Chinese phrasing. A successful optical match can still open the wrong page. It cannot independently explain a glyph or establish an origin. [Measured coverage, controls and failures](../../../evidence/stream-v1/point-and-read/).
