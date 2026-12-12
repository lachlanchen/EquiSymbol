# A glyph interface for small and assisted models

[OpenModel](../../../radial/stream_open_model.py) accepts a string, a photograph, an ordered stream of pictures, a framed PNG or an equal-symbol packet. Each branch keeps the visible cells. A document and a question can arrive through different channels. A captured photograph retains its original pixels, the proposed reading, and an ordered series of rectangles. A cell injected as an image has no trusted name. The model recognizes an exact palette entry by its pixels. The text projection uses U+FFFC for an otherwise unknown shape.

The native decoder and optional local partner use separate language weights. Both pass ordinary output through the [glyph transport](../actions/README.md), including intermediate byte fragments. An explicit image address in the generated answer can select a source rectangle or a picture in a dictionary record. Only the generator can request a record in an ordinary call. The caller can also change a record for a controlled comparison. The partner receives its own input photograph and a second view of the ordered cells. The native text decoder alone cannot distinguish two unnamed cells through identical U+FFFC projections.

## Early implementation check

On the [8,192-update snapshot](../preview/camera.json) we tested four ways of submitting each of four short prefixes, with the ordinary weights and with an [eight-bit CPU release](preview-int8.json). The prefixes came from the camera check and used its original images. Every one of the 32 calls reproduced the corresponding implementation's earlier prompt IDs, generated IDs and log probabilities exactly. The output PNG pages decoded back to the same pixels after removing labels. All 32 generations reached the 32-step limit. This verifies route consistency on four earlier examples. It supplies no new answer grades. Quantization itself [changes three of the four continuations](../precision/README.md).

The two configurations each represent 86,454,753 learned scalars, including the camera and page selector. Their bound assets occupy 354,347,216 and 116,907,720 bytes respectively, excluding the optional library, software and runtime. The smaller loader requires no copy of the floating language matrices. Its accounting includes the full learned projection on the rare rows, stored as a frozen buffer. An initial check omitted this buffer in the count and stopped before inference on the compact branch.

The first training crop on CDLI tablet P239304 also survived an unlabelled round trip through the geometric frame with every RGBA byte intact. Its text projection has one object marker and three native addresses. The sender supplied a false hint. The receiver ignored that hint. Neither the shape's meaning nor the ability to name it follows from this check.

[Replay with input hashes](replay.json) · [CPU audit](../../../research/check_stream_interface.py) · [optional partner protocol](../partner-plan.md). The local models and original source material are needed for reproduction.

## Parallel decoding

[Grouped generation](../../../radial/stream_batch.py) gives each prompt its own rotary origin, causal attention, eligible copy positions, UTF-8 state and stopping rule. Padding cannot provide a syllable or a key. At every step a grouped visual relay reconstructs the actual next input from its spelling and equal-symbol factors. The grouped and serial paths can round differently.

The [one-core check](batch.json) at update 32,768 comprised one document prefix from each of 13 collections plus the four original preview prefixes. It compared all hidden states in each prefix and then generated up to 32 new symbols. All 17 responses and stops agreed. The maximum initial score change was 0.0000391 and the largest change in selected log probability was 0.0000131. The 17 independent calls took 28.83 seconds together. One grouped call took 5.85 seconds, a factor of 4.93 in throughput for this mix. These timings exclude loading and describe this CPU run only.
