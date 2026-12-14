# Reading a page when a letter has no name

In 101 newly selected paragraphs from eight works, an optical detector preserved **134 of 150** inline images as clean, separate crops. It placed every recovered image in order and raised no false alarm on either member of 93 of the 101 paired trials. No plain control paragraph received a false image. The 150 placements cover 64 different bitmaps, including 25 occurrences at private-use addresses. The works were familiar. The passages and the 64 bitmaps were held out from the earlier trial. The paragraphs reuse the original CBETA images in a 24-column reflow. This measures detection and recovery under that printing process. Historical transcription, arbitrary camera photographs and the meaning of the marks require additional tests.

[Design fixed before reading](protocol.md) · [Source counts](sources.json) · [Original output receipt](freeze.json) · [Measurements](result.json) · [Independent recount](verification.json)

## Three different choices at the visual interface

1. Keep a sequence of original cuts. Each position can carry a picture with a provisional name or no name. Preserve even the raw sequence displaced by the insertion of a new crop.
2. Offer the compact [three-digit reader](../reading-layer/scalar/cuts/) as an option for continuous print. The camera remains the stronger transcriber here.
3. Use [learned regions](../inline/regions/) for illustrations. The proposed decision to combine this with a 90% confidence cutoff failed. In the studio the confidence slider starts at zero. The editor can change that setting without retraining.

The detector's clean F1 was 94.37%, with a 95% interval from 89.74 to 99.56% on resampling works. It retained 110/125 placements at ordinary addresses and 24/25 at private-use addresses. Among images seen once in the trial it retained 32/34. An alternative that held out every character below 90% kept 149/150 placements, but proposed 3,050 images and marked all 101 plain controls. This set includes many letters that were difficult to recognize. The union with the detector gave the same counts. The scores of the spelling model do not serve as a calibrated test of whether a drawing belongs to the vocabulary.

Inspection of the first recovered image and all 16 misses suggested an effect of neighbouring pictures. For the [post hoc count](adjacency.json), two reference ink boxes were close if their vertical centres differed by less than 15 pixels and their horizontal gap was at most 12 pixels. The detector retained 11/26 close placements and 123/124 other placements. The first miss in roster order was one of two drawings separated by six pixels. The gap definition was chosen after inspection. A separate trial should evaluate adjacent pictures. [Recount code](../../../research/check_stream_open_neighbors.py).

## What happens to ordinary text

The same 144 sources appeared twice, in two print conditions. The selected documents represent 12 of the 13 collections. Each condition has 61,843 reference characters including punctuation and spaces. Some documents combine multiple lines. Entries give the total edit count and, in parentheses, the number of documents without a single error.

| Reader | Clean | Degraded |
| --- | ---: | ---: |
| Camera with line breaks resolved | 211 (80) | 209 (85) |
| Larger classifier on the cuts | 533 (40) | 343 (54) |
| Compact classifier on the cuts | 659 (31) | 837 (31) |
| Compact without resolving line breaks | 1,935 (0) | 2,115 (0) |
| Compact with illustration detection | 668 (31) | 842 (31) |

The compact path increased the edit rate over the larger reader by 0.204 percentage points on clean print (95% paired interval 0.032 to 0.389) and 0.799 on degraded print (0.584 to 1.044). Both point estimates were inside the one-point operating limit. The second interval extends beyond that limit. Neither condition supports equal accuracy. On the 101 illustrated paragraphs the camera made 175 ordinary-text edits and the compact reader with regions made 809. On the paired plain paragraphs the same counts were 8 and 476. The choice of transcriber matters even if the illustration itself is recovered.

## Re-entry and cost

The [independent replay](../../../research/check_stream_open_print.py) checked 4,410 edit distances, 1,212 image comparisons, 2,940 projections and 2,876 distinct saved streams, including 30,500 returns without a name across all confidence settings. It compared raw crops with the source plane, decoded each binary stream and verified the HTML image representation. A typed U+FFFC and a cell with no name remain distinguishable in the indexed record even if a plain text preview renders both the same way.

Reading, controls and export of the 490 pages occupied one CPU core for 2,424 seconds, with a peak of 1,304,027,136 bytes and zero swap. The median for the shared camera, compact reader and region pass was 2.22 seconds per page. That comparison includes the automatic cuts. Running the larger classifier additionally took a median of 1.56 seconds on cuts already obtained. One timing cannot be subtracted from the other to infer a classifier speedup.

Use `python -m radial.read_glyphs --scan page.png --illustrated --pictures-only --output page-copy` from a checkout with the camera assets installed. See [the implementation](../../../radial/read_glyphs.py). The private CBETA evaluation pages, images and responses are excluded from training and publication.
