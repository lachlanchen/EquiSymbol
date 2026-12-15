# Two typefaces, one illustrated answer

[Read a mixed question](https://lachlan.lazying.art/EquiSymbol/print.html?lang=en&face=alternating&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.) · [用黑体提问](https://lachlan.lazying.art/EquiSymbol/print.html?lang=zh&face=sans) · [Original experiment](../) · [Design](design.md)

Ask for 水 in small seal script followed by bronze. Change the typeface and inspect the glyph stream below the answer. The first row holds the original question. The second shows the marks the model read. The answer starts with your own 水. Its historical drawings come from the [Commons atlas](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters). Unihan supplies the reading and the English gloss.

[![The selected mixed-print 水 and the two drawings returned in order](portable/mixed.png)](https://lachlan.lazying.art/EquiSymbol/print.html?lang=en&face=alternating&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.)

The [English](portable/en-print.png), [Chinese](portable/zh-print.png) and [narrow](portable/narrow.png) views show actual local runs. Use the share controls to save the original question, the returned images and a compact selection. The sheet preserves unlabelled drawings. **Save the offline reader** in the web edition downloads a single self-contained file.

## What broke when the question changed typeface?

We left the directory, the 476,098 learned parameters, the pictures and the question wording fixed. Each of the same 256 headings had five questions in each language. Success required the subject position, heading, ordered list, stop and entire delivered image sequence to agree. These are repeated diagnostics of a failure observed on this panel. They measure transfer between two specified renderings.

| Question | Language | Original | Normalize at lookup | Normalize before reading |
|---|---|---:|---:|---:|
| Serif | English | 1,241 | 1,241 | 1,241 |
| Serif | Chinese | 1,170 | 1,170 | 1,170 |
| Sans | English | 24 | 1,185 | 1,241 |
| Sans | Chinese | 22 | 1,070 | 1,170 |
| Alternating from sans | English | 478 | 1,211 | 1,241 |
| Alternating from sans | Chinese | 433 | 1,072 | 1,170 |
| Only the subject in sans | English | 24 | 1,242 | 1,241 |
| Only the subject in sans | Chinese | 23 | 1,182 | 1,170 |

Each row has 1,280 requests. The initial model pointed to the correct mark in 1,277 English and 1,142 Chinese sans questions. Exact directory matching found the right heading in only 25 and 23 cases. A correction confined to lookup recovered most answers. Correcting the whole question also changed the position and field scores. It gained 56 complete English answers with no losses, and 101 Chinese answers with one loss over the lookup correction. The two gains were 4.38 and 7.81 percentage points, with 95% intervals of [3.2, 5.5] and [6.2, 9.5] from 10,000 paired resamples of the headings.

The last two rows use the known position to render an artificial input. There the lookup correction outscored full correction by one English and twelve Chinese answers. Full correction gained two and lost fourteen in Chinese, with a paired interval of [−1.72, −0.23] points. A change in typeface could itself make the subject stand out. The running model uses no location hints.

The full correction retained all 6,882 primary decisions. On each of the four prints it answered 254/256 bare marks correctly and served an entry for 14/1,056 absent requests. [The recorded decision](result.json) passed the original criteria. All 3,872 uncorrected sans presentations matched the earlier observations. [The frozen outputs](freeze.json) and [anonymous grades](decisions.jsonl.gz) account for 55,494 complete deliveries in three conditions. The archive records the render, selection and delivery times separately.

## One projection, two uses of the pixels

The [alphabet](preparation.json) covers 28,599 entries. Its 28,555 distinct serif images have priority. Of the secondary images, 163 coincide, eight are ambiguous and 28,350 have a unique, different representative. For 26 missing secondary entries the typing interface keeps the serif print. Pairing happens at build time. At inference only an exact 32 × 32 opaque greyscale cell can use the relation. Other drawings still reach the visual reader, and the original RGBA bytes remain available at the selected address. Arbitrary camera photos and novel fonts need separate tests.

No neural parameters were added. The native relation costs 8,261,667 compressed bytes. The [web edition](portable/edition.json) downloads a 10,824,566-byte addition and the verified original page. Its standalone download is 43,895,174 bytes. [The browser test](portable/check.json) compares every second-face entry with the native implementation and checks that an alpha edit disqualifies each. Nine exports, including an anonymous sheet and a framed PNG, reproduce the native addresses and images both online via a local test server and in a disconnected browser. This is a transport test on two example questions.

## Run locally

From the project root, with the [original atlas dependencies](../reader/) installed, try

```sh
python -m radial.trace_print --text 'Show 水 in seal script, then bronze.' --out /tmp/water
python -m radial.trace_print --sheet /tmp/water/ask.html --packet /tmp/water/address.bin --out /tmp/receive
python -m radial.trace_print --image /tmp/water/glyphs.png --out /tmp/see-again
```

The packet holds a position and a sequence of fields. Keep its source and edition alongside it. Receiving an answer needs no learned selector. Asking another question of the returned stream starts a new selection and can produce a different answer.
