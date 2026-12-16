# Visual reader

[Reader](../equisymbol/visual_language.py) · [Browser](../radial/stream_visual_desk.py) · [Verification plan](../evidence/stream-v1/visual-language/studio.md)

Read an answer from a page, cover several marks and redraw them, or ask the experimental pen to write a new sequence. The reader and pen share an optical encoder and a spelling layer. Images stay available even when the spelling layer cannot give a character a reliable name. The local model does not call a teacher.

## Running the local edition

Use the EquiSymbol source checkout with the Studio assets and a verified visual release. Set the environment variables to the directory containing the released `model.json` and its independently recorded SHA-256 digest, respectively. The [deployment check](../research/visual_language/package.py) records that digest as `build.model`. An installation with the built-in visual release can read the manifest from its standard location.

```sh
export EQUISYMBOL_VISUAL_DIRECTORY=/path/to/visual
export EQUISYMBOL_VISUAL_CHECKSUM=REPLACE_WITH_THE_RELEASED_MANIFEST_SHA256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES="" python -m radial.stream_visual_desk --port 8180
```

Open [the local visual reader](http://127.0.0.1:8180/visual) on the computer running the service. The service binds to loopback. An existing EquiSymbol Studio can use the same launch arguments with `radial.stream_visual_desk` as its entry point. Only one service should use that address. The older [origins desk](http://127.0.0.1:8180/library?sample=mountain) uses the separate local collection.

## What to try

1. Open **Travel note** and press **Read the source**. Select a returned glyph to find its source position. An extracted span can still answer the wrong question.
2. Change **Text** to **Print to image** in the source field. This sends the camera a whole PNG made in your browser, without the source string. Select a box to see the crop beside the working glyph. To read a real page, choose **Upload page**. Horizontal print works best. A page can contain up to four million pixels.
3. For an unfamiliar sign choose **One glyph**. Use **Add input** to mix that picture with text, native token IDs or another image in the same field. A single mark retains its original colour and proportions. **Inspect** displays the measured stream.
4. Under **Redraw**, list up to 16 one-based positions. The predictor receives the other cells and an optional cue. Compare the returned pictures with the original cells. **Write** instead gives the pen an instruction and an optional passage. It can generate wrong or incomplete text, particularly on new topics.
5. Select **Glyphs only** to skip the optional spelling. Choose **Use as source** to pass the actual answer pixels to a new request. **Save glyph stream** stores an HTML sheet with its complete images. Select **Saved stream** to feed it back. The JSON record includes model digests, cell addresses and the emitted stream when it fits the export limit.

A known mapping identifies a working glyph in the local alphabet. On a photograph, this may be a mistaken interpretation of the original crop. The separate optical projection guesses a code from the output picture. Its three digits index a Unicode scalar. A score below 0.8 leaves the displayed entry open. The score measures the spelling model's preference and does not establish the meaning or correctness of the answer.
