# Cutting the answer on the original photograph

We changed where a chosen interval is cut out of a photo. The eye and language reader ran again without further training. The original 640 region and interval decisions all reproduced. The return path looked for boundaries in the original line colours after the eye read each resized line. This changes which pixels a selection carries.

| Browser questions | Original cut | Source cut | Paired change, 95% interval |
|---|---:|---:|---:|
| Could any allowed interval return all and only the right ink? | 114/256 | 216/256 | +39.84 pp [33.98, 45.70] |
| Did the selected interval return exactly that ink? | 52/256 | 90/256 | +14.84 pp [9.77, 20.31] |
| Both questions in both fonts, per document | 0/64 | 5/64 | +7.81 pp |

All 38 newly correct answers were gains. No correct answer was lost. This lets us distinguish three failures on the same screenshots. The source cut made 102 previously unavailable answers possible. Forty of 256 were still impossible under any legal contiguous selection. Another 126 were possible but the selected interval did not give the answer. The larger Plane model gave 139/256 correct transcriptions and 16/64 complete documents. Plane's output is judged on wording. The smaller model also needs the original marks in the right positions.

In Noto Sans the new small reader got 39/128, in UMing 51/128 and on the reference print 55/128. Removing the question yielded no correct screenshot answers. A separate check reconstructed the ink at the original coordinates. We resampled 64 documents 10,000 times. This retrospective change passes the registered availability comparison on these pages. It misses the required number of complete documents. Use only as an option on this layout.

[Original test](../screen-glass/) · [Protocol](protocol.md) · [Returns](outputs.json) · [Decisions](result.json) · [Recount](recount.json) · [Code](../../../research/source_cuts/)
