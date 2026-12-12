# Grouping nearby strokes into one image token

A 124,950-parameter [detector](../../../../radial/stream_regions.py) assigns nearby ink to a shared rectangle. On seven previously untested illustrated books, it located 112 of 125 inline images and proposed 28 extra boxes. The preceding [contrast model](../contrast/README.md) located 104 with 69 extra boxes. The new method returned the complete sequence of boxes in order for 60 of 81 illustrated paragraphs, up from 43. Each method raised an alarm on one of 81 matched text paragraphs.

| Rendering of the new paragraphs | Matches | Extra | F1 | Earlier contrast F1 | Complete order | Clean crops |
|---|---:|---:|---:|---:|---:|---:|
| Serif, primary | 112 | 28 | .845 | .698 | 60 | 110 |
| Sans serif | 110 | 27 | .840 | .725 | 57 | 107 |
| Binary | 104 | 28 | .809 | .574 | 54 | 101 |

The [selection](material.md) contains 104 distinct source images among 125 insertions. A music textbook supplies 76 occurrences. Resampling the seven works together gives a 95% interval of +.028 to +.193 F1 for the primary gain. Removing one work at a time leaves a gain of at least .075 after rounding. The earlier patch verifier and single-centre detector found 119 each, with 267 and 480 extra boxes. Transferring proposals from another book gave zero matches. The [primary criteria](plan.md) passed. These paragraphs were typeset from archival material, with image markup hidden at prediction. The books were chosen for their illustrations, and the three renderings share content.

A match requires at least one-half intersection over union, one original per prediction. A clean match in a separate assignment retains at least 95% of original ink, with at least 90% of crop ink inside the original. Order requires no extra or missing boxes and a positional match at every step. The [independent replay](replay.json) used an augmenting path matcher on the raw boxes and original pixel masks. It reproduced all 2,430 method–layout decisions and 27 intervals. This measures segmentation. Identification, transcription and language use remain separate questions.

## Where the new reader fails

On the earlier Chinese book, the regular flowed view retained 20 of 56 drawings, with no false positives. The contrast model recovered 41, also with none. The earlier patch verifier recovered 48 with one extra. On the publisher layout the region model found 74 of 93 with 117 extra. Applying the English result to all Chinese layouts would lose useful images. When source markup is present, [direct import](../source/README.md) preserves boundaries.

## Reproduction

The [fit](fit.json) took 12,288 updates and 4,139 s on a single CPU under a 4 GiB limit. It used no swap. The serialized weights occupy 512,008 bytes. The [cutoff](threshold.json) was .775125 before any new-book inference. Median detector time was 112 ms per rendering in the [prediction run](freeze.json). [All grades](result.json) include 644 older layouts for diagnosis. Each emitted rectangle retained its original RGBA bytes after conversion into the visual alphabet.

The first grader stopped before computing aggregates. The first detector used a different default proposal floor. The [audit](threshold-correction.md) retained the failed release and applied its historical threshold. All 2,343 accepted rectangles matched a separate run at the original configured cutoff. Scores agreed exactly for 2,285, and differed by one or two binary32 units in the last place for 58. No acceptance changed. See the [projection](projection.json), [scoring code](../../../../research/score_stream_region_threshold.py) and [recount](../../../../research/replay_stream_regions.py). Individual source pages, annotations and raw outputs stay local.
