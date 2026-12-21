# Quoting a short answer from visible marks

[Measurements](../../../evidence/stream-v1/quotation-transfer/) · [Reader implementation](../../../equisymbol/answer_ink.py) · [Command](../../../equisymbol/short_answer.py)

Choose `prints` to find a short answer in a completed glyph reply when its typeface may change. This is a CPU model operating on an ordered sequence of cells. It does not read arbitrary unsegmented page photographs or solve the original question. It can only select an interval from the supplied reply. Keep the original reply alongside its selection.

## Use

From the repository root with the project environment active, supply an EquiSymbol reply and a new output directory.

```sh
python -m equisymbol.short_answer answer.eqg \
    --model models/glyph-stream/quotation-transfer/prints \
    --out quoted
```

`quoted/answer.eqg` contains the selected original cells. A nonempty selection also produces `quoted/answer.png`. The zero-based start and exclusive stop, source and output fingerprints and interval probability appear in `quoted/selection.json`. A text reading is available only when all selected marks are identified. A high probability means the reader preferred that interval. It cannot certify the answer.

The same layer can select from a sequence of unknown glyphs without converting the marks to text.

```python
from equisymbol.answer_ink import Reader

reader = Reader.load(
    "models/glyph-stream/quotation-transfer/prints",
    expected="0712d426aabeee306516b0f5181dd80ac1ba9c862e45d671ede2aebf11c39607",
)
# line is a nonempty radial.stream_folio.Folio in reading order.
span = reader.select(line)
assert span.glyphs.cells == line.cells[span.start:span.stop]
```

The [fresh-process replay](../../../evidence/stream-v1/quotation-transfer/deployment.json) checks the first Choice reply in each collection, first in its original print and then in Mixed. All six commands reproduced the archived selection and image. A fresh CPU invocation took 1.18 to 1.61 seconds including startup.

## Scope

The 25,858-parameter state takes 105,184 bytes in safetensors. The interpreter, PyTorch, glyph inventory, transport and original answer producer are additional costs. The layer has no language backbone at inference. The [reference command without a model argument](../visible-answer/) retains the original reader. The alternative `predict` directory preserves the separate hidden-state objective for research.

Prints achieved 184/336 compared with 120/336 for the original model when required to select a correct short answer in both replies to two photographs and all three new printings of each reply. The contents and segmentation were fixed, and most of the questions concerned arithmetic or elementary science. A parser given the digital strings achieved 256/336. When the original text and a reliable parser are available the visual layer has no demonstrated advantage here.
