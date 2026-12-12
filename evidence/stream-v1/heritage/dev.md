# A historical character can look like a whole page at low resolution

A 2,834,985-parameter reader learned from 249,524 distinct historical shapes. The [training set](inventory.json) contains 44,835 shapes from Hanziyuan, 36,077 facsimile shapes from the OBIMD training pieces and 168,612 from EVOBC. The [single-card fit](fit.json) completed 32,768 AdamW updates in 279 seconds including preparation. It used 1.59 GB of allocated device memory on an RTX 4090 D. The inputs included 11,010,048 historical exposures, 1,835,008 single printed forms and the same number of short printed groups. Recorded labels and physical images are kept locally.

### Development only

| Collection | Shapes | Closest binary image correct | Learned first choice correct | Within five choices |
| --- | ---: | ---: | ---: | ---: |
| Hanziyuan | 2,549 | 906 | 1,795 | 2,076 |
| OBIMD | 1,955 | 1,230 | 1,747 | 1,866 |
| EVOBC | 9,203 | 3,793 | 6,877 | 7,663 |
| Total | 13,707 | 5,929 | 10,419 | 11,605 |

The [development rule](../heritage-plan.md) selected a threshold of 0.056 for the joint score. The [automatic classifier](dev.json) accepted 12,888 images, of which 10,331 matched the source label. Stage or collection matched in 12,409 of 13,707 cases. For 253 shapes the character label had no historical training example. The classifier accepted 122 of those and all 122 were wrong.

The reader misidentified zero of 1,086 modern single characters and 15 of 512 short printed groups as historical. However, 81 of 728 line inputs, 36 of 180 typeset layouts and 86 of 156 original book pages were routed to the same classifier. The character decision works considerably better than foreground overlap once the input is known to contain one sign. A user who submits a complete document does not supply this information. The next [routing test](../routing-plan.md) must protect ordinary pages before deployment.

The split excludes identical normalized shapes, but similar impressions and other writings of the same character can remain. Correctness means agreement with the archived reading, including cases of possible scholarly disagreement. See the [source and licensing limits](../heritage-plan.md).
