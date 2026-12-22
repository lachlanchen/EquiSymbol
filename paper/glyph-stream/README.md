# Reading and returning glyphs before transcription

[Research article](nature.pdf) · [Technical preprint](neurips.pdf) · [Reader and examples](../../READING.md)

Can a model answer a question by handing back a mark it cannot name? We keep the marks on the original page available to the writer while it reads a smaller representation. The strongest test exchanges the positions of two unnamed drawings. A success requires four correct choices, two questions on each of two pages. An independent writer passed on 21 of 52 English paragraphs. Removing the questions left zero successes. Returning the right pixels requires both a faithful copy and the right choice.

On ordinary print, a trained update to Qwen3-VL-2B-Instruct raised exact short answers from 31 to 106 of 172 English questions. Crediting the answer anywhere in a completed reply reversed the comparison. Both outcomes matter when choosing a reader. The manuscripts distinguish the pretrained system from models trained independently and report failures on new writing.

## Reproduce the manuscripts

Run the following from the repository root with Python, PyMuPDF, Pillow and a TeX installation with pdfLaTeX, Latin Modern, microtype and the standard LaTeX packages. The technical preprint uses the bundled [2026 style](../visual-language/neurips_2026.sty).

```sh
python paper/glyph-stream/build.py
```

[measure.py](measure.py) reconstructs numerical tables from the released study records. [build.py](build.py) checks the pinned inputs, embeds original images and inspects the compiled PDFs. [evidence.json](evidence.json) records input hashes and the checks on each edition. This rebuild requires no model or GPU. Some training pages and individual replies remain private. Rebuilding the articles does not reproduce a training run.

The distinction between naming and pointing matters on ordinary photographs too. When asked to return both an answer and its location, the reader succeeded on 2,562 of 4,525 bilingual questions after its [written answer influenced where it looked](../../evidence/stream-v1/conditional-ink/). The same map alone gave 2,132. An earlier map with a different use of the written reply gave 1,773. All three location methods used the same answers. On a different task, a [small visual reader](../../evidence/stream-v1/visual-quotation/) can quote a dictionary illustration directly. The [atlas](../../evidence/stream-v1/unavailable-forms/) also tests whether to withhold a drawing when the requested period is absent.

Both editions are public research drafts. The technical edition has a nine-page main text, supplementary analyses and a [reporting statement](reporting.tex). Neither edition has been submitted or peer reviewed.
