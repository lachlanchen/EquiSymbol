# The supplied stream and a fresh encoding

The first launch failed before inference because the empty mount point for the GPU lock was missing. The isolated reader subsequently reached the translation check. It compared a **new compression** of the existing source with the file as received. That assertion fails on the source alone, without loading the writing model.

| Packet | Bytes | SHA-256 |
| --- | ---: | --- |
| Supplied translation page | 40,085 | `2c48307b0dd435f2eb81b5e18df2812bb079fa4c2a0a5c307a1ecfaf1828e10e` |
| Fresh encoding of the same page | 41,358 | `0533aaac6d775e5908a39facd4d469e85b25a1d9497143008f1599156972ef8c` |

Both decoded streams agree. Both have 134 glyphs, the same header and first 8,688 bytes of the original layer including its addresses, the same width, height and RGBA values in every original cell and a byte-identical proposed layer.

Apply the [previously specified distinction](../glyph-studio/reopening.md). Retain the original digest as the comparison with the archived file. A discrepant recompression is admissible only on a source received as a stream, only when the returned input is byte-identical to that file and both layers pass the checks above. Require all output digests to match as before. No deployed assets changed.

The two initial execution logs have SHA-256 digests `28420fe5655b059c98969de41548d832e9c33cd9c5370be36ada9b4f445f094d` and `339d7fb4970c7dcf28d1af36c551141ed5b3e6d6dc496a25a88b7629faa4672c`.
