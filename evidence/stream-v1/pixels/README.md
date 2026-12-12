# Changing a picture changes the continuation

The first word in the [image of a printed line](../preview/prefix-4.png) begins with 汉. The browser read the line automatically. In its pixel grid we replaced 汉 with 楷, then sent the edited PNG back as an ordinary image. The edit changed 398 pixels in one 32 × 32 cell and zero elsewhere. It changed the model's output. Typing the edited sentence gave the same decisions and log probabilities as sending the pixels.

| Grid before | Grid after | Resulting output |
|---|---|---|
| ![Original input](before.png) | ![Edited input](after.png) | ![Generated glyphs](reply.png) |

[![A continuation after the change. The model repeats a phrase.](cjk-grid-reply.png)](check.json)

The Chinese response begins “一个漫长的历程。” It then repeats itself and reaches the 32-symbol cap. The checkpoint had only completed 8,192 pretraining updates. The [language weights](../preview/result.json) match the earlier continuation experiment. This check uses the [newer camera, visible grid and passage selector](../preview/camera.json).

## Reading and changing the intermediate state

1. In Studio, type a line, drop a page or paste an image. The model locates its own text and chooses reading order. There is no manual crop step.
2. **Pixel grid** opens the exact glyph sheet. [Select one tile](grid-kai.png), type one character and press **Replace**. The selection outline is a separate display layer. **Use page PNG as input** sends the raster alone. For long inputs each view contains at most 512 Unicode scalars and the button takes just that page.
3. **View codes** and **Edit** change the symbol sequence directly. **Symbol interface** exports IDs, Unicode scalars or [equal-distance code words](../symbol/README.md).
4. **Output pixels** opens a reply as a native PNG. Sending this PNG back recovered every displayed symbol in this trial. The saved result also keeps the decoder's original IDs, which can differ from a new tokenization of the same text.
5. In Library, **Read image** sends just the selected picture to the camera. The matching entry is intentionally separate. For the first picture under 山 the camera read 山. The base model continued the character as the start of a provincial name. It supplied no etymology.

The [raster convention](../tiles/README.md) uses visible hexadecimal escapes outside the glyph palette. Free-form image recognition can fail. On the first development image from each of three historical collections, the camera read 丁 and 受 correctly. It read 㕢 as 取 with 㕢 second. All candidates and image digests are in the [record](check.json). These are examples. The [larger test](../optics/README.md) measures coverage.

## Reproduction on the research workstation

    python -m radial.stream_studio --card evidence/stream-v1/preview/camera.json
    python -m research.verify_stream_studio_pixels

The second command requires the original private browser downloads and licensed assets. It reconstructs all 13 runs from their respective images or typed inputs, checks the camera, compares every decoder trace and checks the reply pixels. Two runs use the same emoji and new-line test to verify the display of an immediate stop. One checks raw decoding, one checks the second page and one checks the disclosed end window of a 1,612-symbol input. The desktop and the service use loopback only. The model deliberately accepts a saved, lossless grid, while an ordinary scan goes through its optical network.
