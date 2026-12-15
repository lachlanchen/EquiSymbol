# Supply your own alphabet

With the same trained visual encoder, point at a typed letter, a new drawing or one of the cells from a photographed page. The reference is a tape of examples. It can change while the model stays fixed. Each result retains the observed picture, a proposed location in the reference, and the option to return either as original pixels.

[Install 0.4.0](../../../#install-from-source) · [Encoder and limits](../../../../../jepa/impressions/) · [What if the right mark is missing?](../../../../../jepa/impressions/alphabet/) · [Isolation check](isolation.json)

The ordinary page reader works without Torch. The alphabet module uses the `learn` extra. From a checkout with the [system dependencies](../../../#install-from-source) installed, run `python -m pip install '.[learn]'`. With the dependencies already available, the wheel also installs offline.

## Inspect two sources before accepting a substitution

```python
from pathlib import Path
from equisymbol import ILM, Document, Glyph
from equisymbol.alphabet import alphabet

model = ILM()
keys = model.stream("山河水木日月")
page = Document(Path("page.png").read_bytes(), model=model)
bank = alphabet(keys)
alignment = bank.align(page.tape)
for i, hit in enumerate(alignment.hits):
    if hit is None:
        continue
    observed = alignment.original(i)
    proposed = alignment.candidate(i)
    print(i, observed.origin, proposed.projection.text, hit.score, hit.gap)
    observed.visual.cells[0].original().save("observed.png")
    proposed.visual.cells[0].original().save("candidate.png")
    assert proposed.copy.apply(keys).visual == proposed.visual
    break
```

A high score indicates similarity. The largest score need not be correct, especially with a small alphabet. Automatic page input also has to isolate the marks. Use `model.stream(Glyph.from_image(im.convert("RGBA")))` for an image already containing one mark. A reference made of drawings has no automatic text projection. Addresses and output images still work.

An alternative tape supplies another view per column. A blank alternative means that no example is available there. For example, `alphabet(keys, other_print)` returns the first tape's drawing by default. Use `alignment.candidate(i, witness=True)` for the actual view with the highest score. The runner-up must be at a different address. A tie cannot trigger substitution through a gate.

## Calibrate on omitted examples

Use a representative collection of marks known to be absent from this particular bank. Keep the bank, encoder and type of observation fixed while using the estimate.

```python
from equisymbol.alphabet import Gate

def derive(bank, page, absent):
    missing = bank.align(absent)
    cut = Gate.calibrate(h for h in missing.hits if h is not None)
    alignment = bank.align(page.tape)
    working = Document(alignment.visual(cut), model=page.model)
    return working, alignment, cut
```

The derived page contains only pictures. `alignment.return_at(i, cut)` points back to the accepted reference or the unchanged observation. `alignment.projection(cut)` exposes any associated readings separately, including uncertainty at anonymous cells. A small calibration sample can lead to infinite cutoffs, which retain every original. In [two transfer fonts](../../../../../jepa/impressions/alphabet/) an aggressive filter missed many available marks, so there is **no universal substitution threshold**. Keep the original and use the blind channel when generating further evidence. The compact option reproduces a storage diagnostic. It missed the criterion for replacing full precision.

## Train without a transcription

Use different drawings for the same address in each row, with different addresses for different identities. Correspondence between rows is the only identity supervision. The input can also be a single row with random optical perturbations. Repeated identical pictures across distinct addresses are rejected to avoid false negatives.

```python
from equisymbol.alphabet import DEFAULT
from equisymbol.impressions import Trainer, Impressions

def adapt(reference, second_view, steps, output):
    examples = Impressions(reference, second_view)
    learner = Trainer(initial=DEFAULT, arm="detached", device="cpu")
    for _ in range(steps):
        learner.update(examples)
    path, digest = learner.save(output)
    return alphabet(reference, second_view, checkpoint=(path, digest))
```

Pass `initial=None` for a new encoder or a local `(path, sha256)` pair for a previous export. Use `device="cuda:0"` for single-GPU updates. Return `learner.snapshot()` for an independent frozen encoder. Saving writes a new safetensors file without a vocabulary. Restoring this file in a trainer starts a fresh optimizer, prediction head and random stream. The learning API uses a constant step size. The [reported experiment](../../../../../../../research/train_ilm_impressions.py) has a separate warmup and decay schedule.

The `predict` control sends masked-site gradients into the shared visual encoder. `moved` displaces the targets. `detached` trains the auxiliary head independently. Keep unfamiliar images and identities outside training to measure transfer. The [released encoder](../../../../../../../models/glyph-stream/impressions/OPEN.md) uses the detached setting.

## Release checks

Two builds of `equisymbol_ilm-0.4.0-py3-none-any.whl` gave identical bytes, SHA-256 `36a9eb42d32537c55f58260b17031bb3b4cfa2b7f89f7101a8ac3dcf35a30959`. The 21,976,611-byte file contained 218 members. Installation occupied 34,788,670 bytes before dependency files.

The [isolated comparison](isolation.json) reproduced seven earlier readers, the shared document tests, an external tokenizer when supplied separately, paired learning, checkpoint recovery, the frozen visual writer and original image delivery. A book photograph supplied 4,740 measured positions for the new interface. The test checks input handling and refusal with an infinite cutoff. It supplies no transcription accuracy claim. Unfamiliar marks in synthetic fixtures tested copy and training mechanics only. The model outputs for the source tree and the installed package agreed under the [registered procedure](verification.md).
