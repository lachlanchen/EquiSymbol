# A printed sign can have a place without a name

[Original English page](camera/en-0.png) · [Original Chinese page](camera/zh-0.png) · [Model output](camera/en-0-reading.eqr) · [Pixel checks](camera.json) · [Study](protocol.md)

We placed two historical forms of 樊 in short notices about gates. We supplied the horizontal page image and selected the type of surrounding print. The model was given no character identity, location, count or transcription. The two signs appear inline in the reading. Their images survive when the stream is saved and opened again.

[![The two original forms appear within the sentence and at larger size below it](camera/desktop-en.png)](camera/desktop-en.png)

In both languages we exchanged the two forms and read the page again. The [detector](../../../equisymbol/visual_dialogue/ink_slots.py) recovered all eight rectangles in these four images. The two ordinary control notices used A and B instead. The system found no drawings there and returned no selection.

| Print | Original | Exchanged | Glyph positions, starting at 1 | Surrounding text |
| --- | --- | --- | --- | --- |
| English | [Page](camera/en-0.png) · [Stream](camera/en-0-reading.eqr) | [Page](camera/en-1.png) · [Stream](camera/en-1-reading.eqr) | 31 and 64 | Exact in both orders |
| Traditional Chinese | [Page](camera/zh-0.png) · [Stream](camera/zh-0-reading.eqr) | [Page](camera/zh-1.png) · [Stream](camera/zh-1-reading.eqr) | 7 and 15 | Both readings changed 為 to 爲 twice and ， to 『 |

[Chinese reading](camera/desktop-zh.png) · [Narrow view in English print](camera/phone-en.png) · [Narrow view in Chinese print](camera/phone-zh.png)

The original observations and the proposed reading travel together. A written name could conflate the two pictures. A text-only export could also lose them both. The browser uses the pixels from the proposed reading at each unnamed position. We compared its actual inline canvases and enlarged crops with the corresponding regions in the two displayed strips. The browser downloaded and reopened byte-identical streams in Chromium at 1360 × 955 and 390 × 846. The 14 requests stayed on the same computer. No browser errors occurred. The measured check took 13.3 s on one CPU core with a 1.18 GiB peak across the processes and no swap. It included both displays and the checks. The language writer was absent.

The notices and gate assignments are authored examples. The forms are [public domain bronze](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-seal.svg) drawings from Wikimedia Commons, scaled to 24 pixels on the longer side. See the [archived originals](../local-glyphs/) and [composition code](../../../research/glyph_studio/examples.py). These examples show localisation and preservation. They do not establish historical identification, dating or question answering. The larger [paragraph study](../marked-paragraphs/) measures selection conditioned on a question.
