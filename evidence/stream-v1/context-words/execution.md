# The development reader's input

[Training comparison](training.md) · [Original check on every page](../visual-reading/spacing.json) · [Input rule](../visual-reading/spacing.md)

The two printed conditions use the existing compressed files. The supplied-glyph control has one additional dependency. For that control the renderer must print individual signs, including spacing signs that do not constitute valid paragraphs by themselves.

The first launch used the whole-paragraph renderer for individual signs. It stopped on a thin space (U+2009) during the first reader. Its log ends with an exception after the message for 1,024 requests, with SHA-256 `a320167b07786e8508d7b341f8c78269dbd368a835fc0b5907e56edf1232d38b`. The host service measured 83.299 s, 78.269 CPU s and zero swap. No response archive or grade was released. The 512 passage strings contain two occurrences of this separator outside the printing table.

For a comparable run use the [original single-sign renderer](../../../research/visual_reading/spacing.py) in a fresh process for emission and replay. Each supported whitespace character without a tile occupies one anonymous blank. This is the rule used in the earlier comparison. It has no effect on the uncut pages. Pass the existing source signature `daa5f46781d1773139a78fdf5039073eb15bcc639a6689da7540d0f00898b166` and the same program arguments. With the original private input files available, the invocation prefix is

```sh
python -m research.visual_reading.spacing context_words.emit daa5f46781d1773139a78fdf5039073eb15bcc639a6689da7540d0f00898b166
```

Use `context_words.grade` in the corresponding scoring step. Neither step retrains the model or removes a page. The [separate study](fresh.md) uses complete PNG or JPEG pages for every visual reading.
