# Read the drawing before choosing a character

The same glyph can have an exact image and an uncertain reading.
In this browser capture the reader has no accepted spelling for the
drawing in position seven. The bars show 128 activations of the local
visual encoder, scaled to their largest absolute value. Green means
positive. The five percentages are the character classifier's largest
class scores after softmax. They may be misleading on unfamiliar scripts.

[![The editor shows a new mark, its features and the option of keeping it unnamed](drawing-layer.png)](drawing-layer.eqv)

## Inspect or reuse a cell

1. Load the [sample visual packet](drawing-layer.eqv), type a sentence
   or drop a scanned page into the [workspace](../README.md). The page
   camera proposes the cuts and their order. Select a glyph in either
   the input or the answer.
2. Save the original PNG, the single-cell visual layer (`.eqv`), or the
   entire ordered stream (`.eqg`). A packet keeps the image even on a
   machine missing the matching character reader. Raw cuts, when offered,
   preserve the pictures before the optional print projection.
3. Test another reading by selecting a candidate or typing a character
   in the classifier's inventory. The change is flagged. Save the
   changed packet or restore the original scores. **Use reading as typed
   input** opens the proposed spelling as a separate request. Loading
   another person's file uses only the image for generation. A checksum
   cannot authenticate a claimed recognition.

[Browser verification](intercept.json) reopens the actual downloads.
All 5 rubbing regions, 173 tablet regions, 465 printed cells and an isolated
unnamed glyph returned in their original streams. In the illustrated
response for 山, changing the first picture's hypothesis to 水 preserved the
original PNG through a download and upload. Restoring the scores reproduced
the complete 1,020-byte activation packet. The 72-cell response matched
the previous download, including both pictures. These are transport checks.
A preserved glyph can still be a mistaken cut, reading or answer.

## Running the expanded application

Append `--feature-glyphs --reading-room 808302224d63ffb831cd6736480e17386fb2a16e4219f71e75a48f35f9ef80c1`
to the [local reader command](../README.md). The [feature transfer](../../handwriting/character/carrier/compact/)
runs between the camera and the writer and before the final spelling
projection. Each stream processes at most 1,024 distinct shapes of at most
1,048,576 pixels each. Additional positions retain the original lossless
stream. Packet previews use a 3 MB budget. Selecting a cell can recompute
a previously omitted activation in isolation. Floating-point rounding can
depend on batch size.

The interactive library has 495,934 exact-title pages. It opens three
existing indices read-only. A 127,081-byte local supplement makes 1,321
additional pictures accessible. This covers 624 newly illustrated
headwords and adds stages to 561 others. The [independent image check](check.json)
recovered 924 EVOBC, 395 Hanziyuan and two OBIMD picture records.
Only the authorized Hanziyuan training roster was used for new raster
addresses. Pictures are quotations from the named collections.
The [index](index.json) expands interactive access only. It includes
development and test sources. Never use it for fitting or blind evaluation.
Keep the research-use sources on the licensed machine. See the
[historical inventory](../../heritage-plan.md).

In the application check, two differently phrased questions about 水
gave different results. One located the character and returned both
originals. The other missed the title. A complete reference library
does not guarantee a successful lookup. The application does not replace
a missing page with the closest available word.

[Viewer](../../../../radial/stream_desk.py) · [Source builder](../../../../research/build_stream_reading_room.py) · [Download checker](../../../../research/check_stream_desk_features.py)
