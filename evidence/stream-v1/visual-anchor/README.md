# Ask with a drawing, answer with drawings

The question below contains the picture of a subject in place of a printed character. It asks for a bronze form, a seal form and the Mandarin reading. The reader has the complete photograph and a local edition of the atlas. The form name, position and requested answer are withheld.

![Question with the illustrated subject](examples/first/source.png)

![Original bronze and seal forms followed by the Mandarin reading](examples/first/answer.png)

These are the input and output files of the [browser run](examples/first.png). The answer quotes three actual regions from [the opened page](examples/first/entry.png). The [glyph stream](examples/first/answer.eqg) retains drawings without assigning Unicode characters. In the browser, **Use reply as page** loaded that same stream. The [download](examples/first/desk.zip) includes the original query, selected location, ordered actions and source pixels.

| Fixed example | What the reader returned |
| --- | --- |
| [水, picture in Chinese](examples/first.png) | [Bronze, seal and reading](examples/first/answer.png) |
| [火, same surrounding pixels](examples/swap.png) | [Bronze, oracle and reading](examples/swap/answer.png). The second item should have been seal. |
| [水, picture in English](examples/reverse.png) | [Seal, bronze and reading](examples/reverse/answer.png), as requested in the reverse order |
| [水, regular print](examples/print.png) | [Bronze, seal and reading](examples/print/answer.png) |

All four [saved replies](browser.json) returned as the next input with identical bytes, including the incorrect one. The [earlier reader](../open-inscription/) missed all three pictured requests in this walk.

## Run the reader

Use a workstation with the [book update and visual model](../visual-library/interface.md), the [locator](../visual-focus/) and this checkout. The picture edition ships in [forms.html](../../../docs/forms.html). The local model tensors have separate training and installation requirements. No private dictionary text is needed for this edition.

```sh
python -m equisymbol.atlas_reader answer evidence/stream-v1/visual-anchor/examples/first/source.png --device 0 --out water
python -m equisymbol.atlas_reader serve --device 0 --port 8193
```

Open [the local desk](http://127.0.0.1:8193/?lang=zh), upload a question and use the illustrated book action. To make a different question from a drawing, run the [composer](../../../equisymbol/open_inscription.py) separately. The at sign marks where to print the image. The reader gets the finished PNG.

```sh
python -m equisymbol.open_inscription prepare '先给我看@的金文，再给我篆书，最后附上拼音。' --picture drawing.png --out question.png
python -m equisymbol.atlas_reader answer question.png --device 0 --out response
```

## New subjects

The [frozen comparison](result.json) uses 128 new atlas subjects, grouped as 64 matched pairs. Each appears in two languages. The questions reuse the two browser instructions. A complete answer needs the correct heading, all three original regions in the requested order and a natural stop.

| Form of the question | Correct heading, local → global | Complete, local → global | Both changed subjects correct, out of 128 | Paired change in complete answers, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Inserted picture | 167 → 254 | 160 → 241 | 57 → 113 | +23.0 to +40.2 percentage points |
| Picture after simulated camera damage | 216 → 243 | 211 → 237 | 89 → 110 | +6.6 to +14.1 |
| Ordinary type | 230 → 230 | 230 → 230 | 106 → 106 | 0 to 0 |

There were 256 questions per row. The last column resamples the 64 subject pairs together with both languages. The first new clean miss was 甗. The reader found the entry and stopped but selected the wrong sequence. The available [sources](sources.json), [sealed output identities](freeze.json) and [item grades](grades.jsonl.gz) separate address errors from answer errors. The [decision conditions](protocol.md) all passed.

## What the optical search adds

The previous route proposed a single neighbourhood. The new search considers eligible windows throughout the question. It accepts one heading only if a match scores at least 0.94 and exceeds the best competing heading by 0.017. Otherwise the previous route acts. This is an index of known forms printed on a specific grid. Neither the comparison nor the browser cases test novel inscriptions, paleographic dating, unconstrained handwriting or arbitrary scales.

The [search](../../../equisymbol/visual_dialogue/anchors.py) compares block lengths before computing the full inner product. Cauchy–Schwarz bounds the contribution of each 4-by-4 block by the product of its lengths. Summing the bounds leaves every possible winner and competing name at or above 0.923. [Five Lean results](../../../research/formal/VisualAnchor.lean) show when the shortened search preserves the decision, including a condition on rounding error. The [kernel record](proof.json) concerns those assumptions. The [exhaustive check](bound.json) separately tested numerical behaviour on 12 inputs. The position filter and work limits still restrict what can be found.

The [measured run](emissions.json) uses a 2,127,532,032-parameter Qwen3-VL backbone, a 6,225,920-parameter learned book update and 749,355 locator parameters. The search adds no learned coefficients. Its 3,476 templates occupy 29,782,368 array bytes, excluding strings and the source edition. On one RTX 4090 D and one CPU, index construction took 1.35 s and searching all 768 questions took 11.14 s. The complete paired collection took 148.29 s and shared computations when decisions agreed. Those figures do not measure an end-to-end speedup.

Historical drawings come from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters). The [file catalogue](../ancient/chronicle/plates.json) lists contributors, source links, public-domain status and the Unicode License v3 for Unihan readings and definitions.
