# Learning to select a complete printed shape

The writer made 165,707 optimizer updates on two RTX 4090 D cards. The [independent check](fit-audit.json) found the same training exposures as in the [tied](../reciprocal/tied/fit.json) and [independent](../reciprocal/separate/fit.json) drawing conditions. The same correct history was available at every supervised step. Public reports contain aggregates. Training images and weights remain on the research host.

| Exposure | Total |
| --- | ---: |
| Requests, counting repeated presentations | 34,164,584 |
| Input positions | 8,656,392,405 |
| Target actions | 2,004,016,578 |
| Draw a single printed shape | 1,767,755,304 |
| Copy a source interval | 191,803,960 |
| Begin lookup or separate fields | 10,292,730 |
| End of answer | 34,164,584 |

The compact model has 544,774 learned parameters. Its [output table](atlas.json) stores 37,729 distinct 16 by 16 rasters in 9,658,624 bytes. Of these, 214 have more than one possible label. The table is an additional storage cost. A source interval can still return a new picture. The fixed name reader is optional and held outside the optimization. See the [conditional distribution](design.md) and [picture geometry](geometry.md).

## What training measured

The [terminal state](fit.json) was selected by update number. All 95,117 required development drawings had a representable target. The correct-history drawing loss fell from 10.774 to 2.218 nats. The complete path through the drawing head agreed with the target image on 43,203 drawing actions. Requiring the decision to draw as well leaves 42,140. At every prescribed position 213 of 1,290 complete examples had the correct action type, both interval endpoints on copies and the correct branch path on drawings. A wrong early action never affects the later input in this diagnostic. Quality under self-generated histories requires the separate [free-response comparison](../free-generation.md).

## Cost

The largest observed GPU allocation per process was 1,556 MiB with 1,656 MiB reserved. The [allocation check](../allocation/whole.json) covers both workers. The summed training intervals took 7,038.1 s and the enclosing job took 7,177.0 s with 11.0 GiB peak host memory and no swap. The two board counters recorded 0.536 kWh over 7,170.8 s, including concurrent applications. They omit host electricity. These are observed costs under the [shared allocation](../allocation/policy.md). Differences between runs do not isolate the cost of a particular head.

[Complete training curve](curve.json) · [Fixed schedule](schedule.json) · [One-device check](probe-1.json) · [Two-device check](probe-2.json)
