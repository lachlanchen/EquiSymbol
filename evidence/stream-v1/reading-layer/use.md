# A glyph inside the model

[Reading layer](./) · [Free answers](transfer/) · [Full source](../../../radial/stream_intermediate.py)

Open [the local reader](http://127.0.0.1:8180/read) on a workstation running the desk. Drop a picture, paste it or type. The reader keeps one rectangle at every position it can identify. These observations also work on a machine without fonts for those shapes. The text below them is one possible reading. A box there marks a position left in image form.

![Four Chinese characters read from their strokes](browser/reading.png)

### Read a continuous page

Open the [bilingual page](http://127.0.0.1:8180/read?example=paper). The browser draws the two paragraphs before sending the picture to the camera. You can also drop a photograph. Select a character in the reading or a rectangle in the original image to move between the two views. A [small network](../flow/) chooses what to do at a line break. It may keep a paragraph break, insert a space or continue the word. If it joins two lines, only the synthetic separator disappears from the proposed text. The original glyph stream is still available. To keep a doubtful character as a picture, raise the confidence threshold. The [standalone CPU reader](../../../models/glyph-stream/flow/) can save both versions and the correspondence between them without starting the desk.

[![A Chinese character located in both the paragraph and the reading](../flow/browser/page-view.png)](../flow/browser/page-view.png)

### Inspect and change the visual state

Type 日月山水 and select *Vision only, even on typed text*. Open *Change an intermediate value*. At position one, borrow position two and inspect the new proposal. The 384 values going into attention have changed. The original first drawing is still there. Reset restores its visual input. Editing one position can influence its neighbours. Switch to *Exact matches only* to accept a spelling from a verified drawing even when an observation has changed.

The four integers displayed together describe the candidate in a 34,840-character alphabet. They are (a, b, a+b, a+2b) in arithmetic modulo 193. Any two recover the address when the missing positions are known. Such a check detects some forms of damage to the message. It cannot decide whether a candidate correctly names a shape. Even a high score among candidates can be wrong.

### What goes across the interface

* **Source.** Native type uses the spelling that round-trips through the installed glyph table. Print outlines use a larger face when it has exactly one reading there. The two ways of writing 池泉花江 produce different rectangles. For 日月山水, every enclosed outline has two readings in this face, one an ordinary character and one a Kangxi radical. The print option keeps each original native spelling. A scan has no such guarantee. The camera locates rectangles and proposes their order automatically.
* **Observations.** A .eqr file holds one row for every rectangle. Its first 76 bytes give the magic and version, two little-endian unsigned 32-bit dimensions, the visual fingerprint and the reader alphabet digest. The row-major little-endian float32 values follow. The last 32 bytes are the SHA-256 digest of the preceding bytes. The reader rejects damage, mismatched fingerprints or alphabets, nonfinite values and magnitudes above 32. This is an integrity check. Anyone can deliberately recompute the digest, and a new hypothesis can change the answer.
* **Selections.** The visual pointer produces two coordinates. It receives the current view, including any accepted readings. The selected interval is taken from the original input at those coordinates. It therefore survives even when it has no text representation. A correct copy does not establish a correct choice.
* **Generation.** The native writer scores the words at each step. It sends the chosen visual mark or marks and the action boundary before resolving their feedback address. Byte fragments can form a single character on a later step. The final preview uses the reconciled spelling and any available unambiguous outlines. A wholly original bitmap can travel by the image route. The normal vocabulary head cannot draw a previously unseen shape from a verbal description.
* **Files.** Download the displayed mark stream (.eqg), a self-contained, script-free image sheet (.html), or the observations (.eqr). The first two can be dropped back onto the page. The third requires the same source. Any text assigned after re-import is computed again. Keep a copy of the pixels with the observations.

### A browser check with actual replies

The [page checks](../flow/browser/result.json) cover 12 interactions on the newer desk, including a vector change, both languages and the image-only path. For the earlier controls, use [the archived implementation](https://github.com/lachlanchen/EquiSymbol/tree/eb525fc). The [22 records](browser/result.json) come from the local CPU desk in Chromium. The verifier recovered the downloaded files and compared the input cells, changed coordinates, projected readings, code bytes, response cells and emitted marks. A separate native decoder reproduced the complete action lists and stops for two translations and one question. Changing a bit in the observations and trying an intact file on a different source both raised errors.

The command “花园里有一棵树。” produced “There's a tree in the garden.” In the other direction, “The garden is quiet after the rain.” produced “雨后的花园里，” and then stopped. Pooling the compatible next marks gave a longer reply about the scent of flowers. Neither retained “quiet”. The browser also returned “The garden” when asked what was quiet. Selection, translation and free explanation are distinct abilities.

![Native output at the time the writer stopped](browser/translation.png)

A [seal impression catalogued as 櫅](../visible-law/return/) occupied one position with no spelling. The optical proposal 纃 was wrong. The exact policy kept the drawing, and both downloads returned the same 144 × 195 rectangle. The selection problem here has only one possible position. Asked what it could see, the writer said “the sun”. This figure establishes that the pixels survived. The writer failed to identify them.

![Unencoded source with selection in the desk](browser/anonymous.png)

The seal photograph shown here comes from Kyoto University's Chen Changzhi edition, NIJL and CODH/DHII, [Seal Character Dataset](https://doi.org/10.20676/00000390), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The browser shows a resized view. The [original](../visible-law/return/returned.png) is preserved separately.

[Browser verifier](../../../research/check_stream_reading_desk.py) · [Phone layout](browser/portrait.png) · [Implementation](../../../radial/stream_reading_desk.py)
### Run locally

This research release requires the local models named in the manifests, including the fitted camera, fonts, native language model and pointer. A source checkout contains the training scripts and hashes. Some weights and licensed data stay on the training workstation. From the repository root on a prepared host, run the following command once.

```bash
python -m radial.stream_desk --card evidence/stream-v1/assistant/model.json \
    --sha e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608 \
    --illustrated a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9 \
    --passage joint 88711013b0e47ca44edb0e5760bdbe3a7501079bd8b3d7657322277ff57bb911 \
    --reading-layer da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83 \
    --outlines --visible-marks
```

The desk listens on the local host. The [reader](http://127.0.0.1:8180/read) also accepts [an image-only document](http://127.0.0.1:8180/read?example=ink) as its first input. Use the same server to open the [original image page](http://127.0.0.1:8180/ink).
