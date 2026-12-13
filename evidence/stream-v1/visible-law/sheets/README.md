# Read the answer in its original ink

[Open on the workstation](http://127.0.0.1:8180/ink) · [Download the page](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/visible-law/sheets/ink-only.html) · [Original glyph stream](../../impressions/ink-only.eqg)

[![The readable sheet with 15 original cells including spaces, two identical water signs and three identical letters](grid.png)](ink-only.html)

The [example](../../impressions/) uses eight sign positions and seven spaces. The three letters at the end look identical. They have a single shared picture here. Its pixels alone cannot distinguish Latin, Greek and Cyrillic. Enlarge the signs, switch between continuous reading and individual cells, or print the page. The body needs no fonts. The file uses no scripts and makes no external requests.

On the [workstation](http://127.0.0.1:8180/?mode=reference&ink=path), choose **Ink before decoding** to read the model's visual decisions. In this mode we retain the original rectangles from the generator before reading each address. Byte fragments and line marks can appear in the stream. Other modes offer **Read as images** from the completed output. **Save ink page** writes a standalone HTML file. Drop that file into the source pane to reuse its images. The importer accepts only the saved format. It checks dimensions, compressed lengths, checksums, image order, markup and the complete stream fingerprint. Keep the original file. Printing, screenshots and browser “Save As” can change it.

## What comes back

Each distinct picture gets one RGBA PNG. The page orders those pictures by local reference. The continuous view reduces empty side space on ordinary grey tiles. The grid exposes each complete image, including spaces and line marks. The page does not store a Unicode transcription, suggested readings, logits, or the locations of the images in a parent scan. Its hash protects against accidental changes, and does not authenticate authorship. The [implementation](../../../../radial/stream_ink_sheet.py) limits an interactive file to 13,500,000 bytes.

The [pixel replay](replay.json) began with all 303 archived framed PNGs from the two [visual writers](../). Across 65 outputs per model, the offline pages preserved 12,546 native and 12,440 assisted marks, including their order, dimensions, RGB and alpha. An independent PNG decoder recovered the same streams. These include both generation policies and an edited answer per model. This checks transport, including wrong replies. The example above is a separate [font ambiguity check](../../impressions/).

```sh
python -m radial.stream_ink_sheet evidence/stream-v1/impressions/ink-only.eqg --output paper.html
python -m radial.stream_ink_sheet paper.html --output recovered.eqg
cmp evidence/stream-v1/impressions/ink-only.eqg recovered.eqg
```

The CLI converts native streams with the project alphabet installed. The example made this round trip byte for byte. Different spellings with identical ink cannot be recovered from a saved page. The original stream and source remain useful for checking an interpretation.

## Round trip in a browser

[Chromium check](browser.json) · [Reproducer](../../../../research/check_stream_ink_browser.py)

We selected the first correct match, wrong match and refusal on the [drawing panel](../../heritage/open/lookup/) and used the same English questions with each of the three output settings. The two visual policies exported their intermediate marks for the four generated answers. The ordinary setting exported the two final answers. Each of the three refusals exported the source picture. The saved pages opened in an offline browser context. Both display settings worked. Independent PNG decoding recovered all 1,243 marks and resubmission reproduced all nine native files byte for byte. Of the 1,243 marks, 75 had no exact reading.

An initial test incorrectly required every glyph to remain nameless after resubmission. An unlabelled image can be a perfect match for a character printed by the native alphabet. The final check requires an unlabelled page, an exact visual match, and the same automatically recognized characters after import. It also includes the wrong answer in the round trip.
