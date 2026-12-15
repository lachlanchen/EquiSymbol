# What 77.8 times faster filling costs

The smaller model uses neighbouring pictures. Changing the order of the visible ink reduces its exact repairs from 985 to 53 complete gaps in the standard printing, and from 951 to 43 in the second printing. Erasing the context leaves zero complete gaps in either. But the original model recovers over twice as many gaps. We retain it as the default.

The [protocol](protocol.md) fixes eight gaps (16 characters) in each of 384 previously studied paragraphs, printed twice. We saved the replacement images [before interpretation](freeze.json). A separate image reader names each predicted character. Each printing below has 6,144 hidden characters, 3,072 gaps and 384 pages. The last column counts complete gaps copied with the original cells visible.

| Printing | Field | Correct characters | Complete gaps | Complete pages | Visible |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Fixed | 1,892 | 882 | 0 | 2,797 |
| | Shifted | 2,082 | 985 | 1 | 2,812 |
| | Wide | 2,776 | 1,346 | 2 | 2,871 |
| | Original | 4,339 | 2,151 | 95 | 3,050 |
| Composed | Fixed | 1,743 | 806 | 0 | 2,592 |
| | Shifted | 1,985 | 951 | 0 | 2,625 |
| | Wide | 2,621 | 1,239 | 2 | 2,731 |
| | Original | 4,137 | 2,042 | 61 | 2,952 |

Shifting improves on the fixed field by 3.35 and 4.72 percentage points. The paired 95% intervals against the original are −39.65 to −36.26 and −37.21 to −33.79 points. Even the wide field loses at least 24 points at the upper endpoints. Resampling kept whole paragraphs together within each of twelve collections. The comparisons share the same pages.

At the fixed confidence threshold, the shifted reader offers 787 and 676 complete readings and misses 85 and 71. The original offers 1,819 and 1,670 and misses 22 and 25. The reduction in coverage therefore buys no improvement in reliability. The first gain and first loss for each comparison appear as paragraph and gap indices in the [results](result.json). These are diagnostic texts reused from the earlier study.

## Cost of returning the ink

Including the shared canvas, restoration uses 717,120 parameters (2,868,480 bytes) against 39,230,656 (156,922,624 bytes). Alternating the engines on one CPU core across the first sixteen paragraphs in both printings gave a median paired speed ratio of 77.8. The separate medians were 7.51 and 701.69 ms. Every timed image matched its saved digest. The comparison excludes interpreting characters, serializing the full page, and language generation. It provides no estimate of the speed at equal quality.

[Image production](../../../../../research/emit_small_canvas.py) • [Readback, paired intervals and clock](../../../../../research/check_small_canvas.py)
