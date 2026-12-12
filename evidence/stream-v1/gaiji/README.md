# A missing font character can remain a picture

An electronic text sometimes stores the character itself in a separate image. We tested two ways to read the same paragraphs, with and without that markup. The [CBETA Foundation](https://cbeta.org/) supplies the [XML](https://github.com/cbeta-org/xml-p5/tree/7a838f655fbcc8232caccf9c155857e658452779) and [external Han characters](https://github.com/cbeta-org/gaiji-CB). We used them locally for noncommercial evaluation under the [source conditions](https://cbeta.org/copyright). They were excluded from fitting this reader. No passage, source picture or prediction stream is distributed here.

[Selection](plan.md) preceded extraction. The [roster](sources.json) has 73 illustrated paragraphs from 17 texts, each paired with a paragraph of similar length in the same work. The 13,318 positions include 96 external characters, 55 distinct images and 17 recurring images. Nine sites have private-use encodings and 87 have ordinary code points. All are external Han characters. This panel does not establish transfer to other scripts.

**With markup.** The [importer](../../../radial/stream_tei.py) reads the actual image at the named position. After removing the text annotation, both the native and Qwen-compatible address spaces recovered all 96 images and the ordinary text. A value can be replaced at one position while preserving the rest of the stream. This measures typed and visual transport, without calling a language model to guess the character.

**With pixels only.** We flattened each paragraph to a 24-column, horizontal 32-pixel layout, stripped names and coordinates, then [froze the readings](freeze.json) before scoring. A match needs intersection over union of at least .5 with the original ink bounds. A clean extraction contains at least 95% of that ink and at least 90% of the returned ink belongs to the character.

| Method | Found of 96 | Clean | False proposals | F1 | Illustrated pages in exact order of 73 |
|---|---:|---:|---:|---:|---:|
| [Automatic](../inline/switch/README.md) | 90 | 90 | 1 | .963 | 68 |
| Contrast | 90 | 90 | 1 | .963 | 68 |
| Regions | 94 | 94 | 0 | .989 | 72 |

The automatic route chose contrast on every page. No detector raised an alarm on the 73 plain paragraphs. The switch passed the original rule, although the other detector did better. A complete stream of ordinary optical cuts covered 96 of 96 sites after tightening each cut, with 13,135 additional boxes. That coverage alone does not tell a reader which cells require separate image addresses.

The [second calculation](replay.json) reconstructed all 13,591 crop digests, tight boxes and one-to-one matches from source pixels. All 90 accepted true detections under the automatic policy matched the original tight bounding box exactly. We also uploaded the first hit, false proposal and miss through the local browser. All three exported streams matched the archived bytes, and each retained a separately downloadable original stream. Median gate plus selected detector time was 121 ms on one core. The separate optical camera took a median 267 ms. The [full results](result.json) include every document and failure address.

The flattened images use authentic text and artwork in controlled typography. This experiment establishes neither a decipherment nor the ability to locate a specific missing word in an arbitrary photograph.
