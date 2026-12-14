# Turning predicted ink into a printable glyph stream

A visual writer can leave a diffuse mark where it meant a letter. This model takes the pixels of that mark and chooses a whole drawing from 48,348 possibilities. It returns the input unchanged alongside the proposed print. It does not need to assign a character name.

## Run the standalone head on CPU

From the EquiSymbol root on a machine with Python and the [stream dependencies](../../../requirements-stream.txt), use a new directory.

```bash
python -m radial.compact_glyphs \
  --ink evidence/stream-v1/page-encoder/impressions/interface/examples/opaque/raw.png \
  --packet --output my-prints
```

Open `my-prints/original/answer.html` and `my-prints/printed/answer.html`. Each has all the glyphs embedded. The files named `answer-000.png` preserve the individual cells and `answer.eqg` preserves the EquiSymbol packet. The two different `ink.png` files are horizontal rows of generated marks. Supply your own single-channel grayscale PNG, 16 pixels high and 16 pixels wide per position, dark ink on a white ground. The result's addresses identify pictures in this version of the bank. The log scores are conditional on the submitted ink. A plausible rendering can spell a wrong answer.

Use this layer on a predicted image. If a rare or unencoded mark already survives in an original scan, preserve it. The printer can only choose an image from its bank. A user can take either stream forward.

## What the public command reproduced

The [isolated installation](../../../evidence/stream-v1/page-encoder/impressions/short/tail/package/clean-install.json) used only public project files with locally installed Python dependencies. Three saved rows were run with packets on and off, each in a fresh CPU process. All six proposed rows matched the corresponding dense outputs byte for byte. The examples come from a [fixed earlier demonstration](../../../evidence/stream-v1/page-encoder/impressions/interface/). They exercise the installed interface. Accuracy was measured on the larger study below.

| Original gap | Raw prediction | Compact print | Reading of the print |
|---|---|---|---|
| M□on | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/interface/examples/moon/raw.png" alt="Raw output for moon"> | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/short/tail/package/moon.png" alt="Predicted print for moon"> | o |
| s□□n beside two anonymous marks | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/interface/examples/opaque/raw.png" alt="Raw output for opaque"> | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/short/tail/package/opaque.png" alt="Predicted print for opaque"> | ig |
| 甲□文 | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/interface/examples/oracle/raw.png" alt="Raw output for oracle"> | <img height="48" src="../../../evidence/stream-v1/page-encoder/impressions/short/tail/package/oracle.png" alt="Predicted print for oracle"> | 影, an error for 骨 |

Peak process memory reached 573 MiB with this installation of PyTorch. The heaviest route opened 70 project files totalling 26,326,608 bytes, including the output layer, image bank, packet assets, source code and evidence. Python and third-party libraries add to the storage and memory requirements.

## A smaller output layer

The classifier has **1,150,844 parameters** and a separate image bank. It assigns individual scores to the 2,048 most frequent drawings. Four coordinates in a field of size 223 share parameters across the rest. The distribution sums over eligible images once. It never treats the four coordinates as independent text predictions.

In a [new comparison on 669 paragraphs](../../../evidence/stream-v1/page-encoder/impressions/short/tail/), the dense classifier recovered 5,655 natural gaps and the smaller model recovered 5,646 of 10,704. The training-time parameter ratio is 11.14 for this layer alone. The model with its painter and visual encoder uses 22.2% fewer parameters overall. Only 39/3,492 rare positions were correct under preferential masking. A classification improvement is a long way from reliable inference of a missing character.

The optional `--text`, `--stream`, `--frames` and `--scan` modes make predictions by invoking the separate [page checkpoint](../../../evidence/stream-v1/page-encoder/fit.json) on the local workstation. They require `--holes` or a text `--marker`. The `--read` option also needs the checkpoint to interpret the resulting row. The public `--ink` command works without it.

## Provenance

The released weights are the [frequency fit](../../../evidence/stream-v1/page-encoder/impressions/short/frequent.json). The 12,377,088-byte image bank orders unique 16 × 16 grayscale ink tiles by their SHA-256. The tiles come from [typeset training characters](../../../evidence/stream-v1/reading-layer/sources.json) with font fallback and the project's reversible typing palette. They contain no text order. See the [Noto CJK](../tiles/fonts-noto-cjk.LICENSE.txt), [Hanazono](../tiles/fonts-hanazono.LICENSE.txt) and [additional typeface notices](notices/).
