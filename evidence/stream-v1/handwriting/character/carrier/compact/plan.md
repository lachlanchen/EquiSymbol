# Carry the features that determine a reading

The [full activation](../plan.md) transmits 199,648 bytes of character
scores even on a single small sign. A model already present on the
recipient has the same 24,956 prototypes. For proposals produced by its
encoder, the 128 image features before this multiplication determine every
score. Test one change to the interface. Move the shared projection across
the lossless channel.

## Representation

Save the binary32 feature bits, the fourteen classifier style logits,
a blank indicator, the original geometry and RGBA bytes, an explicit
optional intervention and integrity checks. No automatic character
index, caption, transcription or inference from the filename goes into
the activation. Send raw bytes when lossless deflate would cost more.
Use the least power-of-two width that can hold this particular glyph.
Its integer Walsh transform is one interceptable vector. The decoder
can recover the image without running the neural network. To reconstruct
the original full field, the decoder additionally needs the same frozen
prototype table. No information about the encoded label of the original
image is ever necessary. Preserve the exact, longer format for arbitrary
changes to individual logits which cannot in general be represented by
128 features.

Verify rejection of damaged packets, invalid geometry, nonfinite
features, mismatched models, trailing data and overlarge expansion.
Expose optional single-character changes separately from automatic
readings. Never accept a valid checksum as proof of a model decision.
Never replace artwork with a font character automatically. A stream can
read, return, change a hypothesis and export one intercepted cell at a time.

## Eligibility

On the same 7,020 previously recorded images replay every automatic
decision, reconstruct the old activation and all edited scores, and
compare every resulting byte to the previous registration wherever
available. Also check the [camera](../../../../desk/camera.md) material
and both previously selected Kyoto head images in the identical order.
For the first four images per script, return in order and reversed through
the current native mixed decoder. Include the first image on its own and
the first case without an accepted reading. Keep every failure.

Compare bytes to the full wire, to the expanded full activation and to
the RGBA array. Report per-image and median elapsed times, model footprint,
peak memory and transfer costs. Require all exact RGBA results, no change
in accepted labels or top five, no change in exact restored full vectors
when decoded locally with this reader, no unmarked edits, and at least a
fourfold reduction in median transmission bytes on the handwriting set
before switching to this transfer. Keep an uncompressed image-only path.
These are repeated measurements of a transport. They do not establish
recognition accuracy or universal bit-level agreement across hardware.

One CPU core, 5 GiB host memory, no swap, two hours per test. Keep source
images and individual readings local, under the previous research-use
conditions. Do not train on or select a recognizer by these cases.

## Floating-point contract before measurement

The handwriting archive used batches of 32. The browser replay used
singleton calls. Match those groupings for the encoder. A batched matrix
product and its single-row equivalent can land on opposite sides of a
2⁻³⁶ rounding boundary. For batched capture allow a compressed plane of
signed differences of at most **one unit** per score relative to the
one-row projection, with an explicit count and cost. It has neither
a winner nor a label field. Omit the plane when the rounded scores
agree. Stop on any larger difference. Always digest the entire original
integer score array. The receiver must reproduce the exact digest before
returning a hypothesis. Measure disagreements before the correction as
well. Report the natural single-item case separately. This provision was
set before testing the compact representation.
