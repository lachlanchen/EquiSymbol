# An optical check can add correct and incorrect labels together

The reader processed 39 additional complete pages containing 269 drawings. Nineteen of the pages had appeared in an earlier study of ordinary text. None repeated a page raster or a heading from the other column groups. All the caption types had occurred in training. The new pages therefore test restoration of familiar print on other drawings. Evidence for previously unobserved label sequences comes only from the [earlier diagnostic](../open/README.md).

The gate admitted 38/39 pages. The other scan scored .935, below the locked .95 threshold. The reader matched 258 of 269 drawings with 260 returned. It kept 260 original rectangles and 551 smaller caption glyphs. A single optional subject suggestion was right on 35/39 pages allowing printed variants, 32/39 with the primary spelling. All labels and headings are model annotations checked visually with the originals, without independent human verification.

| Input to the label decision | Correct /269 | Wrong | Missing | Entire pages /39 | Edits /577 characters |
|---|---:|---:|---:|---:|---:|
| Whole label | 254 | **0** | 15 | 31 | 35 |
| Individual letters | 234 | 24 | 11 | 20 | 52 |
| Earlier combination | 255 | 1 | 13 | 32 | 31 |
| Learned verifier | 255 | 2 | 12 | 33 | 30 |

The verifier compared three render scales of each isolated letter and the ink, size and spacing of the sequence. A single regression predicted the correctness of the spelling without access to character identities. The gain over whole labels was 0.026 correct names per page (paired 95% interval −0.051 to 0.128). Two fresh errors replaced 金文 with 金义 and named 草书 by its second character alone.

On the two familiar groups the verifier gave 366/378 correct but only preserved 359 of the 361 previously correct readings. Errors rose from three to five. Both [adoption criteria](study.md) failed. Keep the whole-label reader as the default source of suggestions. Supply the neighboring print, raw glyph stream and separate open spelling for inspection. A high conditional score can be attached to the wrong piece of a line.

## Reproduction

[Selection rule](verifier.md) · [Source seal](sources.json) · [Label seal](reference.json) · [Fit](fit.json) · [Predictions](freeze.json) · [Results](result.json).

The 69 coefficients occupy a [5,482-byte file](verifier.json) including centering and scaling. The initial limited-memory solve reached its iteration limit after feature extraction. Full BFGS converged on those identical 1,868 training and 108 development vectors. The two processes used 54.1 and 2.2 CPU seconds. A verification call took a median 113 ms across the additional pages, counting zero time for the rejected scan, excluding layout and subject prediction. The [replay](../../../../../research/grade_stream_agreement.py) checks the actual crop bytes and all three output collections before comparing with the sealed transcripts. The scans, per-page references and output images stay private.
