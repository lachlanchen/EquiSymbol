# Changing the inference device

For 2,048 earlier screenshots the one-core reader selected the same book as the GPU on every rechecked request. On another 2,048 browser questions none of the rechecked titles changed correctness. The broad browser criterion still failed, as it did on the GPU. Repeating the 62 earlier one-core requests reproduced their discrete outputs. This is a repeatability check on already seen pages.

| Source | Pages | Changed rectangles | Changed working glyphs | Changed working title |
| --- | ---: | ---: | ---: | ---: |
| Earlier screenshots | 2,048 | 21 | 20 | 0 |
| Browser | 2,048 | 165 | 112 | 3 |
| Paragraphs | 624 | 27 | 2 | — |

All three changed titles belonged to English development questions in Ming. In four browser cases the physical crop changed. Working-stream equality is stricter than a correct title. Paragraphs yielded 1,610 edits after removing spaces, or 0.725% of reference characters. Only 74 whole paragraphs were exact with spaces.

The [initial capture](freeze.json) used PyTorch 2.11.0+cu130 on CPU with one thread, oneDNN active and the highest matrix multiplication precision setting. The 4,720 inputs took 259.8 seconds in total with a 1.04 GB job memory peak. The largest score changes at shared sites were 0.00501 for presence and 0.00293 for spaces. This comparison includes production settings on both devices. It does not isolate any particular kernel. Save backend details and actual glyphs as well as the resulting title or book when reproducing a request.

See the [fixed comparison](protocol.md), [paired observations](grades.jsonl.gz) and [recomputed decisions](result.json). The two captures were complete before the cross-device scores were computed.
