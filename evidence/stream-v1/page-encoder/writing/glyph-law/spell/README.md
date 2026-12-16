# A printed word can outlive its text label

The visual writer chooses a drawing or lifts part of the page. Unicode is optional. The reader here gives a finished strip a spelling **after the last decision**. Three choices are available.

* `unique` reads a drawing only when exactly one name produces it.
* `learned` reproduces the ordinary network's modal spelling on a fixed bank of drawings.
* `compatible` chooses the highest-scoring name that prints the exact drawing in this face. The reader returns all the alternatives too.

Lifted cells use the original exact recognition rule. An unrecognized cell keeps its pixels in the saved strip and has no name. A placeholder in the text view refers to the picture at that position. Calling either reader leaves the visual history untouched.

## Read a saved history

From the repository root, point the command at the history directory created by the [writer](../../../../../../equisymbol/writer.py).

```bash
python -m equisymbol.printable "$history"
python -m equisymbol.printable "$history" --text
python -m equisymbol.spell "$history" --mode learned
python -m equisymbol.spell "$history" --mode unique --no-copies
```

The first two commands use the [short code](printable/). The other commands use the [compiled table](compiled.json). Both report physical cells, so a lifted interval may contribute several characters. Neither command calls the language model or supplies the writer with repaired text. The learned option preserves one choice per stamp. It cannot recover logits or replace the optical reader on arbitrary input images.

## Most alphabet entries and most printed characters give different impressions

We [specified](protocol.md) two CPU passes after the original translation study and before comparing the new spelling policies. We compiled in groups of 256 stamps and [checked](verified.json) in groups of 127 with independent sums over the permitted names. Out of 37,515 unique stamps, 33,723 ordinary predictions would print differently from the input. The same happened on 60 of 214 ambiguous stamps. This is an unweighted diagnostic covering rare drawings.

In the [actual histories](original.json) the writer chose the drawings very unevenly. Shared emitted 151,254 new cells. Of these, 38,631 admitted more than one spelling. Requiring a printable choice changed only 26 cells across 25 replies. Dense changed 32 of 150,571 cells across 29 replies. Neither change affected the pictures. The full CPU table recovered the ordinary interpreter’s answer text on all 4,096 replies. A different device can still change close floating-point ties.

| Writer | Unique only | Learned | Compiled | Printable | Printable minus learned, 95% interval |
|---|---:|---:|---:|---:|---:|
| Shared | 0.174877 | 0.304662 | 0.304662 | 0.304854 | +0.000192 [+0.000071, +0.000339] |
| Dense | 0.179745 | 0.311522 | 0.311522 | 0.311810 | +0.000288 [+0.000118, +0.000488] |

The scores reuse the four [translation groups](../translation.md), with 512 sentences each. We kept the original stops and paired both directions in 10,000 draws. The difference between declining ambiguous readings and choosing among them is far larger than the difference between the two interpreters. No estimate here measures fluent meaning. The additional evaluation in the [protocol](protocol.md) is separate.

## What the time buys

Five alternating warm passes on one CPU core over 3,396 newly drawn cells from the first 64 eligible Shared replies gave medians of 33.56 ms with the network and 0.546 ms with its compiled table. Reloading cost 7.2 ms for the interpreter and 83.7 ms for the full table. These timings exclude source copies and serialization. They measure the last step only. They say nothing about the speed of producing an answer.

The compiled data add 339,370 bytes beyond 9,813,870 bytes for stamps, inverse and name lists. Many exceptions make this representation inefficient. The [printable reader](printable/) needs just 28 more bytes on top of those same assets. The original projection file occupies 10,899,540 bytes and serves other purposes too. None of these byte counts includes Python packages, the writer or the optional spelling of lifted marks.
