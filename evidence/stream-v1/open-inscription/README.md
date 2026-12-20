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

## An ancient form inside the question

| Question contains | Generated title | Modern print index | Index with drawings | Correct page given |
|---|---:|---:|---:|---:|
| Oracle-bone drawing | 2/256 | 2/256 | **229/256** | 255/256 |
| Modern print | 193/256 | 223/256 | **223/256** | 255/256 |

A question contained one visual subject. In Chinese it asked for bronze and seal forms and the Mandarin reading. In English it put the seal form first. The writer returned three original page images and stopped. The subjects were 128 entries in a known publication. Their oracle drawings were resized and inserted in 64 matched pairs of photographed sentences per language. The proposed title has to open the page before any response rows can be selected. With the illustrated index, 102/128 pairs of historical requests and 98/128 pairs in modern print had both members right. The gain over print indexing alone for historical requests was 88.7 percentage points (paired 95% interval 84.4 to 92.6). The first missed historical subject was 貝, read as 宀.

This identifies a copy of a catalogued drawing. It does not decipher an unfamiliar inscription. [Registration](protocol.md) · [Sources](sources.json) · [Sealed outputs](freeze.json) · [Scores](result.json) · [All question-level grades](grades.jsonl.gz). The first scorer expected a stored Boolean property. The [corrected loader](../../../research/open_inscription/scored.py) reconstructs the visibility decision from the original fitted class and checks it against the presence of a crop before applying the original scoring functions. No answers were regenerated.

The browser exposed a separate failure. Using the ordinary [question composer](interface.md) instead of the study’s typesetting, all three questions with an inserted picture missed, even though [水 in modern print](examples/print.png) worked. In [Chinese](examples/first.png) and [English](examples/reverse.png) the reader located the 水 picture but declined the match. For [火](examples/swap.png) the locator did not select a crop. The [four recorded runs](browser.json) include both the actual replies and the intended fields. A different rasterization or wording can make the strong result above disappear.
