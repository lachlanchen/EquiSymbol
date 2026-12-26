# The two drawings at the start of an answer

![The model's actual browser reply to the question about 山](view.png)

> Can you show two different old forms of 山 and tell me what they have in common?

A typed question was printed for the model. It wrote the heading 山, opened the corresponding [page](paper.png) and chose the oracle-bone and bronze drawings. It then read three images together, the page, its selected drawings and the printed question. Its answer starts with those drawings. The words that follow are the model's own. A drawing in this reader is a quotation. Its provenance can be checked independently of the words around it.

[Whole reply](answer.png) · [Complete glyph stream](answer.eqg) · [Two drawings without any words](drawings.eqg) · [Open and rearrange the marks](https://lachlan.lazying.art/EquiSymbol/marks.html) · [12 browser checks](check.json)

The Wikimedia Commons drawings are modern transcriptions, all in the public domain. See the histories for [oracle bone](https://commons.wikimedia.org/wiki/File:山-oracle.svg), [bronze](https://commons.wikimedia.org/wiki/File:山-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:山-seal.svg).

## Try it

In a full checkout with the [local weights and dependencies](../../visual-values/usage.md), run `python -m equisymbol.study_reader --serve --columns off`. Open the printed loopback address. Select **Illustrate** and type a question. The public edition uses a small historical atlas. Access to the project’s separately licensed dictionaries requires local files. The numbered page lets you check each returned drawing. Open **Ask about these drawings** to ask a second question with just the selected pixels.

## What failed

The first browser run could ask a question but stopped at the first illustration. Its prompt encoder admitted only two images. The new three-image turn checks the order and length of each placeholder. In two fresh browser runs, 11 of 12 requests returned a readable packet that we reconstructed from the actual answer image and its cut positions. One requested entry was absent. These were selected demonstrations with repeated questions and different editions. There was no independent grading.

The model returned 126 minutes for a trip from 07:46 to 09:12. The correct time is 86 minutes. It answered a location question correctly and left the rescheduling out of a translation. With the combined local books it answered a question about the Greek roots of *telephone* and selected a clerical form of 水 that it then described as modern Mandarin. It also chose only one drawing for a two-form request about 明. A stop signal or a reversible packet does not certify the explanation.
