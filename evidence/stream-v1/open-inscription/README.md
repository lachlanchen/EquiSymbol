# A written answer between two pictures

[水 in the browser](mixed/water.png) · [The page the model saw](mixed/water/entry.png) · [Raw answer](mixed/water/answer.png) · [Reusable glyphs](mixed/water/answer.eqg) · [Local commands](mixed.md)

A reader asked in Chinese for the oracle-bone form of 水, its pinyin and the seal form, in that order. The model opened a page where the seal form came first and the oracle-bone form last. It returned the original drawing in row 5, wrote **shuǐ**, returned the drawing in row 1 and stopped. The row numbers and script captions in the interface identify the source of each picture. The model selected the pictures and spelled the intervening word.

[![Browser showing the photographed question, a sequence of two original drawings with the word shuǐ between them, and the source rows below](mixed/water.png)](mixed/water.zip)

## Two failures on the same edition

* [Reverse order](mixed/water-back.png). The English question asked for seal script first, pinyin, then the oracle form. The writer reversed the drawings correctly but wrote “water, liquid, lotion, juice”. That is the definition on [the original page](mixed/water-back/entry.png).
* [Missing form](mixed/earth-missing.png). Asked for the oracle-bone form of 地, the writer substituted the bronze form. The [page](mixed/earth-missing/entry.png) contains no oracle-bone form. Asking for the [available bronze form](mixed/earth.png) produced the same sequence.

Two further examples show [木 from a photograph](mixed/tree.png) and [牛 on a narrow screen](mixed/ox.png). All six [original input files or strings](mixed.json) match the previously specified questions. The [browser check](../../../research/open_inscription/mixed.py) recovered every row, writing step, final stop and displayed image. All six answers could be passed back as a page.

## Interpretation and sources

These are familiar questions on a different edition, chosen to make the behaviour inspectable. Use the [paired comparison](../inline-glyphs/) for scores on other entries. The model can read type and reproduce an uncoded drawing. This operation quotes a reference book and can choose the wrong item. The drawings are attributed [Wikimedia Commons forms](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters) classified as public domain in the [file catalogue](../ancient/chronicle/plates.json). That catalogue records filenames, contributors, hashes, public links, render details and the Unicode License v3 for the Unihan readings and definitions. The image data already travel with the [offline edition](../../../docs/forms.html). The 2B Qwen3-VL backbone supplies pretrained visual and language knowledge. The book update, the mixed writer and physical stream interface are trained or implemented here. The footer names the ordinary conversation weights. The [run record](mixed.json) identifies both trained book updates.

A separate [pictured-subject test](protocol.md) asks whether an image embedded in a question can serve as the heading. Its [local commands](interface.md) need the trained locator.
