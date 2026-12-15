# A book page in the browser

[Open an old printed page](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en&sample=leaf) · [Ask the English question](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en) · [试读中文](https://lachlan.lazying.art/EquiSymbol/book.html) · [How we tested it](design.md)

Drop or paste a picture. Inspect the proposed cuts, then click a cell to see the original ink. Type a question or load a second picture. A reader trained on visual passages selects a contiguous strip of the page. Save its pixels, the intervening image cells or the code pointing into that source. Drawing in a cell or importing a previously unseen shape is enough to test the reader without an alphabet. The answer can remain an image.

![Automatic cuts on the printed leaf](leaf.png)

## Where the answer comes from

The [camera](../../../column-phase/) estimates the writing direction and cell boundaries. Readers can inspect or replace any cut. The address network and its original browser weights are shared with the [short reader](../../glance/offline/). It scores overlapping views, repeats the same question in each and compares proposals in page coordinates. A local answer can span up to 96 glyphs. The source can hold up to 8,192 cells, with separate limits on the question, image dimensions and saved formats. The 80-byte EquiSymbol address needs the same page to recover the answer. This use of a code saves the vocabulary lookup for copying a strip. It supplies no translation or historical interpretation.

On a deliberately long input of 8,062 anonymous cells, eleven views produced 769,392 proposals. Both browser sessions selected cells 4,644–4,646 in one-based numbering. The interface recorded 375.5 and 348.3 ms respectively. This measures a single selection in a warm browser. It says little about answer accuracy or reading across distant passages.

The [English passage](typed.png) yielded “Tom”. Exchanging the two names in the input changed the answer to “Lee”. Token pieces, UTF-8 bytes and cells with their character names removed preserved the original selection. [Drawing over the initial](pen.png) changed the answer to “Back”, an error. In the [Chinese example](han.png) the answer was 小, missing the second character of 小周. On the [printed lines](print.png) the reader returned the longer “Moon orbits the Earth.” The [cell editor](cell.png) and [narrow layout](mobile.png) show the same model.

The old printed page is a **training example for segmentation**. It has no question or accepted reading. Eleven proposed columns contain 87 crops, including slivers and cuts through the stamp. One inspected 128 × 229 crop becomes 72 × 128 for the reader. Full-resolution source ink is available separately. Horizontal Chinese in two columns remains a known failure of the camera.

## Long-page arithmetic

The [numerical replay](numerical.json) retained the first 16 distinct articles per language in the [frozen comparison](../), with one question per article, once with the publisher's paragraph and once with the article. This gives 64 requests. One English article had 9,511 cells and exceeded the browser limit of 8,192. Of the remaining 63, 29 required more than one window. Every returned start, length, address packet and RGBA sequence agreed with the original model.

| Input | Requested | Measured | Multiple windows | Largest absolute difference in raw scores |
|---|---:|---:|---:|---:|
| English paragraph |16|16|3|0.0000382|
| English article |16|15|15|0.0000477|
| Chinese paragraph |16|16|0|0.04765|
| Chinese article |16|16|11|0.06510|

Across 9,928,944 interval scores, the [replay program](../../../../../research/check_book_numerics.py) compared the WebAssembly reader to the previous Torch output. Given the same window scores, two independent reductions over 7,604,976 legal intervals agreed on all maxima and differed by at most 1.1 × 10⁻¹⁴ in normalized mass. See the [per-request measurements](rows.jsonl.gz). Agreement tests the implementation of the reader. Correctness of an answer and the quality of automatic page segmentation require separate tests.

## Reproduce the checks

Run `python -m radial.pack_book /path/to/EquiSymbol-Book.html` in the checkout with a new output path, or save the portable copy in the interface. The [hosted file](../../../../../docs/book.html) verifies the companion reader before use. The self-contained file has SHA-256 `00fb2652c947f97e582f108754e52df3541eccea1dbfc4180320e78a2dca3551`. All computation stays in the browser. The offline check recorded only the local file request.

The [original run](browser.json) and [second run](replay.json) each include 16 selections. The first capture script reused two screen names for answer images. The [revised checker](../../../../../research/check_book_browser.py) uses separate directories and verifies all seven screenshots after the run. The images above come from that second capture. Elapsed time changes the display. All 16 starts, lengths, serialized codes and hashes for source, answer, address and framed cells agree across the two runs. The [camera measurements](../../../column-phase/) and [reading benchmark](../../glance/) report separate tasks.

The vertical printing blocks come from the [Old Movable Type Dataset](https://codh.rois.ac.jp/omt/dataset/), second edition, [DOI 10.20676/00000416](https://doi.org/10.20676/00000416). 『古活字データセット』（カラーヌワット・タリン作成／国立国会図書館所蔵）, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tarin Clanuwat compiled the material distributed by ROIS-DS CODH from the National Diet Library [historic printing](https://dl.ndl.go.jp/pid/2544701). The reader marks the cuts on a scaled copy of the opening leaf, side 2, of *Tsurezuregusa*. No English book pixels are distributed.
