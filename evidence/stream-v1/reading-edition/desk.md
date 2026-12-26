# What came out of the visual reader

**[Open the offline viewer](https://lachlan.lazying.art/EquiSymbol/marks.html)** · [Save the single HTML file](../../../docs/marks.html) · [Run the model](usage.md) · [用中文](usage.md#直接用中文提问)

The model answered a typed question about 水 without requiring a photograph. It opened the entry with three drawings for that character and chose the oracle-bone and seal forms, in that order. The first is [cell 2](samples/water.json) and the other is cell 108 in a 279-cell answer. Both match the original drawings in this edition. The explanation overlooks the four short side marks beside the central stroke in the first picture. Compare the original [oracle-bone](https://commons.wikimedia.org/wiki/File:水-oracle.svg) and [seal](https://commons.wikimedia.org/wiki/File:水-seal.svg) illustrations from Wikimedia Commons, in the public domain. The chronology is limited to this atlas.

[![The model’s original two drawings and its written explanation](samples/water.png)](samples/water.eqg)

## Take a mark back to the model

Open the [viewer](https://lachlan.lazying.art/EquiSymbol/marks.html) in a current browser. It runs offline after loading. Start with the recording of 水. Choose **Collect this cell**, **Next drawing**, **Collect this cell**. Pick the first drawing again. Use **Export EQG** to keep the three original pictures. To combine words with these pictures, expand **Turn a line of text into glyphs**, type a question and choose **Place this line before collected images**. Save the full EQG. The collection holds up to 256 cells. Typing makes an input. Obtaining a new answer requires the [visual model](usage.md).

The [three-cell file](kit/collection.eqg) and the [Chinese question with drawings](kit/mixed.eqg) below came from these operations. Run from the repository root with the supplied files. Each command uses a fresh output folder and one GPU.

```bash
python -m equisymbol.ilm_reader --kind glyphs --ask evidence/stream-v1/reading-edition/kit/mixed.eqg --out three-marks
python -m equisymbol.ilm_reader --ask 'Which of these three drawings are identical?' --page-kind glyphs --page evidence/stream-v1/reading-edition/kit/collection.eqg --out separate-marks
```

In the [browser session](browser.json) **Use as source** fed the whole [illustrated answer](samples/water.eqg) back into the reader. Its fingerprint agrees with the source of the [second reply](samples/reentered.png). That reply again says “three wavy lines”. An intact picture permits a fresh reading but does not guarantee a fresh interpretation.

## Nineteen recorded turns

A new installation contained only the 461 files named in the [checkout](../../../ilm-reader-files.txt), 326,881,721 bytes. We used the original locally cached Qwen3-VL-8B-Instruct snapshot, fonts and installed dependencies. The release loaded from the sparse copy without the private shelf, historical camera or test solutions. The existing cache and system packages were accessible. The first package check incorrectly treated the two public guides as private results. The [check](../../../research/reading_edition/install.py) now permits exactly these two documents from this evidence directory. That attempt stopped before setup. The successful setup took 25.2 seconds. One fresh command took 60.1 seconds through exit, including its separate model load. The browser process took 57.5 seconds and peaked at 17.08 GiB allocated on one 4090 D. The 8B model itself is absent from the 327 MB checkout.

* The [typed question](samples/typed.json), [token list](samples/tokens.json) and [saved glyphs](samples/glyphs.json) all produced the same visible request, answer file and answer “45”. The standalone command gave the same glyphs and lossless image. Each of the five writers then gave “42” after a request to subtract three. Switching writers did not carry attention history from another model.
* The [parcel](samples/parcel.png) test requested the mark for a particular step. The [location question](samples/location.png) requested the place of receipt. The browser downloaded both a spelling and the cropped [source pixels](samples/location-source.eqg). An [image submitted with a Chinese request](samples/image.png) also produced Chinese writing.
* An [English word-origin question](samples/origin.png) produced a short explanation. This was free generation without a cited dictionary. The screenshot records what was said. Check a scholarly dictionary for historical claims.

These examples test the interface. They carry no estimate of general language accuracy. The browser rejected an invalid file and the local server closed after the tests.

## Verification

[All 19 replies](samples/) have a packet, a lossless image and a trace of the reading. The [two-implementation check](kit/inspection.json) read 901 cells with the Python and browser implementations. It also exercised 73 Unicode strings, transparent pixels, repeated names for the same drawing, and eight corruptions. All eight damaged inputs were refused. The public reader accepts complete canonical factor codes. The browser rejects damaged factors before any attempted correction. A compact display trims horizontal whitespace, leaving all source bytes in the packet.

```bash
python -m research.visible_packets.build /tmp/glyphs.html
python -m research.visible_packets.check /tmp/glyphs-audit
```

The check needs Playwright and its matching Chromium binary. It opens the generated page without a network. It checks every complete Python reading, the recovered proof rectangles, the order and original pixels of collected marks, and the re-encoded sequence. The [viewer](../../../research/visible_packets/) includes the 28,533-character display palette, its licence notices, the native byte vocabulary, space and line break. A visible hexadecimal tile carries an unlisted Unicode scalar. A drawing without a scalar travels as a separate RGBA rectangle. See the [desktop](kit/desktop.png) and [Chinese phone layout](kit/phone.png).
