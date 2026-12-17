# Time to read a question on a printed page

[Method](profile.md) · [Measurements](stages.json) · [Reader](../alphabet-attention/) · [Code](../../../research/reading_time/stages.py)

The original reader took a mean of 6.033 ms to give a first answer on a PNG and 6.649 ms on a smaller JPEG. Medians were 5.669 and 6.313 ms. Every call began at the original bytes, ended with spelling and preserved the selected ink. The first 32 **training** requests each ran five times in each format on one RTX 4090 D with a single CPU thread. We use this sample to design a faster implementation.

A separate instrumented call split the same procedure into consecutive stages. On 320 comparisons all original and instrumented answers matched the first full pass, including the selection probability, source and emitted picture fingerprints, spelling and holes. Additional synchronization can change the times. Means over complete instrumented reads were 6.085 and 6.725 ms. The columns below are milliseconds. Medians do not add.

| Work | Mean PNG | Mean JPEG | Median PNG | Median JPEG |
| --- | ---: | ---: | ---: | ---: |
| question | 0.016 | 0.017 | 0.015 | 0.015 |
| decode | 0.946 | 0.764 | 0.920 | 0.739 |
| bands | 0.300 | 0.301 | 0.289 | 0.286 |
| resample | 0.171 | 0.861 | 0.141 | 0.818 |
| detect | 0.808 | 0.842 | 0.773 | 0.794 |
| cuts | 0.404 | 0.427 | 0.389 | 0.401 |
| question keys | 0.625 | 0.631 | 0.157 | 0.155 |
| alphabet | 0.603 | 0.620 | 0.589 | 0.594 |
| runs | 0.647 | 0.665 | 0.573 | 0.578 |
| language | 1.265 | 1.275 | 1.253 | 1.257 |
| extract | 0.254 | 0.277 | 0.232 | 0.234 |
| spell | 0.045 | 0.046 | 0.042 | 0.041 |

The largest individual cost on each input is the language calculation. Together the image operations up to and including cutting out glyphs take 43.2% of instrumented time for PNG and 47.5% for JPEG. More efficient conversion of compressed print and whole lines could save work while keeping the existing language parameters. A separate measurement on real documents must include all the conversion work and verify the answers before claiming deployment savings.
