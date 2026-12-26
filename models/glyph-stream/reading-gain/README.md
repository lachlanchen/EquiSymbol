# Gain for the 8B reader

[Result and limits](../../../evidence/stream-v1/reading-gain/) · [All 100 demonstration replies](../../../evidence/stream-v1/reading-gain/gallery.md) · [Measurements](../../../evidence/stream-v1/reading-gain/desk.json)

Gain replaces the normalisation vectors before attention and the feedforward layer in each of the last ten reading blocks of [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). The checkpoint holds 81,920 bfloat16 coefficients and occupies 165,592 bytes. The reader still requires the 8B backbone, camera and glyph interpreter. The [loader](../../../equisymbol/read_gain.py) checks both the update and the coefficients it replaces and restores the originals when the session closes.

## Try the model

From a complete checkout on Linux with a 24 GB GPU, install the [fonts and runtime](../../../evidence/stream-v1/reading-desk/usage.md). For a sparse checkout use `reading-gain-files.txt` in place of `reading-desk-files.txt` and add the chart directory for this example. Use a fresh output directory per call.

```bash
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.read_gain --sight \
  --text 'What word in the legend labels the blue curve?' \
  --page evidence/stream-v1/survey-reader/sources/sine.png \
  --photo --phrase --limit 32 --out reply
python -m equisymbol.read_gain --text '请用一句话说明，木和林的字形有什么联系？' \
  --limit 96 --out chinese
python -m equisymbol.read_gain --serve --port 8198
```

Open [the local reader](http://127.0.0.1:8198/) while the last command runs. Omit `--sight` to keep a typed question as type. A saved `answer.eqg` can be a new question with `--glyphs` or a page with `--page`. The PNG shows the visible reply. The packet preserves marks that have no text transcription. Treat a capped answer as incomplete.

## What changed

The reader earned 78.10% printed-question credit on TextVQA, up from 75.12% for the original. Both answers were correct on 67 of 256 passage pairs, against 23 for the original and 100 for the larger Ink update. The interval for English to Chinese translation crossed the allowed loss. The label **experimental** applies to this model. It can mistranslate, omit details or change spacing when asked to copy. Neither version reproduced its first completed reply exactly from either of the two input formats in the demonstration.
