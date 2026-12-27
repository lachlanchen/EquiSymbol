# Can one reader use its own reply?

[Reader](../../../../equisymbol/language.py) · [Requests](../../../../research/page_budget/client.py) · [Checksums and costs](../edition.json) · [Independent check](../checked.json)

The same loaded model took all ten turns in an isolated installation. Each folder has the visible request, the entire answer image and a reusable `answer.eqg`. These are selected examples for testing the interface. They do not estimate accuracy.

| Inputs | What the reader returned |
|---|---|
| [Text](text), [native token IDs](ids), [saved glyphs](glyphs) and a [picture of the question](photo), each with the same [table](../../glyph-page/examples/glyphs/) | **77** for the Chinese column of the upper Action row. All four answer packets match byte for byte. The photograph here is a clean rendering. |
| [144 passengers and 12 seats per boat](boats) | 12 |
| [Translate the last bus departure](translation) | 周五晚上8点40分，末班公交车发车。 |
| [Illustrate 馬](illustration) | Two genuine drawings followed by a Chinese explanation. The order is **wrong**. |
| [Read the whole answer](reread) and [read just the two drawings](drawings) | Horse in both cases |
| [Automatic reference choice](automatic) | south as the opposite of north |

## A correct name with an incorrect order

The question asks for oracle-bone and then bronze forms. The reader points to rows 2 and 3, bronze followed by oracle-bone. The prose cannot establish the attribution of the drawings or their relative complexity. The second animal question sees just the two marks from [drawings.eqg](illustration/drawings.eqg). No caption or previous words are passed along.

![Original retrieved plate](illustration/reference.png)

![Complete reply, in the order produced](illustration/answer.png)

The public-domain plates from Wikimedia Commons are [seal](https://commons.wikimedia.org/wiki/File:馬-seal.svg), [bronze](https://commons.wikimedia.org/wiki/File:馬-bronze.svg) and [oracle-bone](https://commons.wikimedia.org/wiki/File:馬-oracle.svg). [Original file and license records](illustration/source.json) include each revision and the exact payloads addressed in the returned sequence.
