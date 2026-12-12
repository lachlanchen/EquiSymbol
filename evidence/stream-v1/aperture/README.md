# Keep a short group together

The page reader sometimes split a single sign, chose a different writing direction or cropped too close. On the degraded development set, a single strip at the supplied rotation read 1,479 of 1,595 modern strings exactly. The page reader got 1,102. Undoing the *known* tilt gave 1,500. That last [diagnostic](diagnosis.json) uses hidden simulation parameters and cannot be deployed.

The [automatic input layer](../../../radial/glyph_aperture.py) proposes a whole strip only when the image and its foreground fit a small region. It evaluates the same trained line network at five slopes from −8° to +8°. Each distinct greedy read is scored on all five views, summing the CTC alignments including the frames that emit nothing. The reader averages **probabilities** across slopes. It accepts the best nonempty proposal if its mass reaches 0.24 and otherwise uses the page reader. This finite candidate list can omit a higher-probability string. No known slope or extra trained parameter enters inference.

| Development inputs | Count | Before | Automatic | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Original modern | 1,595 | 1,537 | 1,566 | 32 | 3 |
| Simulated capture of modern print | 1,595 | 1,102 | 1,515 | 421 | 8 |
| Of these, single Han characters | 1,024 | 621 | 1,001 | 385 | 5 |
| Original historical | 1,959 | 1,467 | 1,468 | 1 | 0 |
| Simulated capture of historical signs | 1,959 | 1,413 | 1,417 | 4 | 0 |

The [comparison](dev.json) meets the [development criteria](../aperture-plan.md). Across the 3,190 short modern reads, median single-core time was 24.7 ms and the 95th percentile was 44.8 ms. Of 728 other line images, 156 original book pages and 180 typeset pages, 25 lines and one typeset page met the size and density conditions. Two line strings changed, both incorrect before and after. No other control changed. Raw control counts in the receipt cover only the eligible cases. The [test](../../../tests/test_glyph_aperture.py) also sums every alignment of a small alphabet and checks repeats, unequal view lengths and empty strings.

These are development measurements. Blur, lighting, tilt, JPEG encoding and noise were simulated. The result cannot estimate performance on arbitrary photographs or rotated single characters, whose intended orientation can be ambiguous.
