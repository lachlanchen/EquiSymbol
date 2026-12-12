# Keeping pages out of the sign classifier

The [original classifier](../heritage/dev.md) reduced 86 entire book pages to one sign. A second, smaller network checks the distribution of ink before admitting a proposed single sign. If it declines, the model reads lines from the original image. There is no caller-supplied crop, mode or spelling.

[Training](training.json) used 32,000 historical drawings, 14,336 printed or composite images and 4,444 page views and excerpts from 288 training pages. The [18,417 learned parameters](fit.json) take 76,364 bytes with normalization and headers. The predeclared [decision](../routing-plan.md) selected the lowest development threshold satisfying the ordinary-print error limits. [Calibration](dev.json) retained 10,330 of 10,331 correct historical calls and reduced false historical calls from 203 to zero on 728 lines, 180 typeset pages and 156 original book pages. Fourteen of 1,598 separate modern print controls still triggered the sign path.

## From an image to reusable symbols

[Single-core calls](full-dev.json) started again from the raw pixels. The final column counts exact strings including the ordinary line reader when the historical model declined. It compares readings against the source label. It gives no credit for a correct historical category alone.

| Development input | Images | Admitted as a sign | Correct sign | Exact final string |
|---|---:|---:|---:|---:|
| Hanziyuan | 2,549 | 2,356 | 1,772 | 1,776 |
| OBIMD | 1,955 | 1,947 | 1,746 | 1,746 |
| EVOBC | 9,203 | 8,583 | 6,812 | 6,822 |
| Modern Latin and digits, single | 62 | 0 | 0 | 50 |
| Modern Han, single | 1,024 | 0 | 0 | 1,001 |
| Short Latin and digit groups | 256 | 14 | 0 | 221 |
| Short Han groups | 256 | 0 | 0 | 254 |

The model returned 10,344 of 13,707 historical labels exactly. Two EVOBC predictions varied between the batched GPU calibration and the individual CPU calls. Both were wrong on both devices. Every one of the 15,305 final readings survived re-entry as text and as symbol indices. All 806 sampled error-correcting streams yielded the same text. With one CPU thread the median call took 11.9 ms and the 95th percentile 54.4 ms on this collection of short inputs. A full sheet costs more. Restore took 187 ms.

The largest remaining routing error is the confusion of short Latin groups with complex single signs. These are development results. The [source conditions](../heritage-plan.md) limit the scope to new drawings and forbid public redistribution of the local historical collection and weights. The [public print reader](../../../models/glyph-stream/) runs independently.
