# Verify a heading before substituting a crop

A confident reader can point at a **different** word in the question. In the earlier [location study](../visual-focus/) every one of the 63 proposed replacements on the fresh English word questions was wrong. The [new reader](../../../equisymbol/visual_dialogue/verified.py) first checks for the whole proposed heading in the picture. Where the two readings disagree, a sufficiently strong whole-heading match preserves the original reading. Otherwise an accepted crop can supply the entry address. The reader sees no correct title. The [rule](protocol.md) has no language switch.

## Independent subjects

The [new evaluation](result.json) used 128 character families and 96 English word families, four questions per family. Each reply must open the right page and return every requested source region in the right order before stopping. The other two panels in the results are diagnostics.

| Heading | Requests | Ordinary writer | Optical replacement | Verified replacement |
| --- | ---: | ---: | ---: | ---: |
| Chinese character | 512 | 290 | 389 | **434** |
| English word | 384 | 352 | 307 | **352** |

The verified reader found 453 of 512 Chinese headings and 373 of 384 English headings. Compared with the ordinary writer, it gained 144 complete Chinese replies with no losses (paired 95% interval +21.9 to +34.4 percentage points). Compared with optical replacement alone, it gained 49 and lost four (+5.5 to +12.3 points). All 49 proposed replacements on English words were declined. This recovered 45 complete answers (+8.1 to +15.9 points against optical replacement), leaving the original English outcome unchanged. Intervals resample whole families.

These numbers apply to pictured requests in two supported typefaces over a fixed local edition. A heading that occurs in a question can still be the wrong subject. Answer generation quotes actual images from a reference. The test does not measure open-ended historical explanation.

## Use

Install the [local dictionary and learned writer](../visual-library/interface.md) and the [locator](../visual-focus/). The verified decision adds no trainable parameters. In the [joint collection](emissions.json), measuring optical evidence took 3.60 s over 896 requests. The original heading generator, visual locator and answer selection have separate costs. The complete collection took 190.24 s including both controls.

```sh
python -m equisymbol.visual_dialogue.verified --device 0 --serve 8192
python -m equisymbol.visual_dialogue.verified '牛字先给我甲骨文，再给我篆书，最后附上拼音。' --device 0 --out ox
```

The [interface replay](application.json) recovered the intended headings on four previously seen questions across text, token IDs, glyph streams, equivalent picture files and a camera transformation. The first four formats produced identical records within each question. Three browser submissions agreed with direct calls and all three output streams were reused byte for byte. One of the four questions exercised the experimental mixed writer. Matching a record verifies transport, not semantic quality.

The [public picture edition](../visual-anchor/) provides an alternative for questions that *contain* the drawing itself, with downloadable sources and answers.
