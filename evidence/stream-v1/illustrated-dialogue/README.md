# Finding a character and returning its actual drawings

The compact language model trained in this repository answered **475 of
512** English and Chinese questions completely. Keeping the same catalogue
reader and using a much larger language model to write the answer gave
**472 of 512**. A complete answer had to include two specified drawings in
order and a numbered source quotation. The compact model's 37 errors all
began at title selection. Of those questions, 29 led to no article and
eight to a different article. An accurate transcription of a wrong entry
still counted as a failure.

[Question and rule](protocol.md) · [Records and exclusions](counts.json) · [Questions](panel.json) · [Archive](freeze.json) · [Scores](result.json) · [Repeats](interactive.json) · [Independent count](recount.json)

## What the reader had seen

The 128 characters and their articles were familiar to both trained
writers. The 306 historical illustrations for these questions differ from
their training images in raw pixels and in the inputs to the two visual
encoders. Earlier optical work used this collection. We asked four written
question patterns per language. Each family received one question in each
language and a second version reversing the two requested periods. All
questions went through the same visual interchange. None supplied the page,
title address or target pictures. This measures use of different drawings
with familiar articles and structured requests. It does not measure free
historical reasoning about an unfamiliar script.

In [the previous comparison](../glyph-dialogue/) the larger model often
failed to request the right title. In this experiment a single native
reader predicted it for both writers. Each writer received only the
corresponding document and request. The language components have
79,524,480 and 1,720,574,976 parameters. The latter uses
[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)
with the native visual sensors. The parameter counts exclude the adapters,
camera, catalogue, and the separate title model needed by the partner.
The [native](native.json) and [partner](small.json) manifests give the
component counts. The experiment compares these systems for this task
only.

## Original order and changed requests

| Language and writer | Right article /256 | Both images /256 | Complete /256 | Both orders complete /128 |
| --- | ---: | ---: | ---: | ---: |
| English, native | 227 | 227 | 227 | 113 |
| English, partner | 227 | 226 | 226 | 112 |
| Chinese, native | 248 | 248 | 248 | 123 |
| Chinese, partner | 248 | 247 | 246 | 121 |

Full credit required the exact article, the correct modern character and
Mandarin reading with tone, a natural end, exactly the two original
pictures in order and an exact numbered quotation of the specified
origin, analysis or hint. The additional stricter quotation check left
all totals unchanged. A mnemonic can be quoted correctly without providing
evidence of historical origin. Of the 475 complete native replies, 407
cited an origin or analysis and 68 cited a mnemonic. The partner reversed
two image pairs and missed one additional full statement. It gained no
complete pairs over the native writer. Its paired difference was −0.78
percentage points in English (95% interval −2.34 to 0.00) and −1.56 in
Chinese (−3.91 to 0.00). The [registered](protocol.md) superiority
criterion failed. We retain the native writer. Across both languages and
orders it passed on 108 families and the partner on 105.

When captions and pictures moved together, the native writer followed
the correct pairs on 475 requests. When pictures moved under unchanged
captions, it followed those substituted drawings on all 475. The partner
followed 475 and 473 picture pairs, respectively. In the latter intervention
an accurate pointer can carry a false attribution. The [edition
check](../visible-law/source/) can flag a mismatch with an installed
record. Neither copying nor a positive record check verifies the history.

## A single request

With local weights and the reading room installed, ask for a character
and two periods. The directory receives the intermediate streams and
the visible output. The example makes a new request. Its output is not a
test reference.

```bash
python -m radial.stream_joint_consultation \
  'Show me 山 in oracle bone and seal script. Give the pinyin with tone and a numbered English origin note.' \
  --writer native --policy path --out mountain
```

An attached page supplied by `--document` takes precedence. A user can
provide an image or save the visible intermediate stream in `.eqg` and
return it without inventing a reading for each drawing. Under the
[best-path rule](../visible-law/) the model emits the chosen ink
before the terminal action is read back for feedback. For the assisted
comparison use `--writer small --fit 2cb53f83b64792e5befd9b9eb2f6f6f2747d495b69854e29952c8db8d3cf5425`
on a fresh output path.

On the first eight families the [native](single-native.json) and
[partner](single-small.json) interactive paths each repeated all 32
title choices and retained 26 complete answers. The four missing English
entries stayed missing. Of 28 emitted sequences, 28 native and 27 partner
sequences matched their batched actions exactly. Complete scores were
unchanged. On one RTX 4090 D the median time including title search after
loading was 0.951 s for native and 1.906 s for the partner. Peak allocated
device memory was 0.50 and 3.95 GB respectively, excluding transport,
browser display and other processes. These timings include misses.

The [independent verifier](../../../research/recount_stream_joint_replies.py)
counted 3,072 outcomes across both writers and three arrangements,
including 174 no-article outcomes. It rechecked 239,149 output actions,
5,781 emitted image occurrences, 14 intervals and 64 individual requests.
The source records, queries, drawings, weights and per-question outputs
stay private. Only methods, hashes and aggregates accompany this report.
