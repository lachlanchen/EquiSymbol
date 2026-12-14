# Layout examples reduce errors on neighbouring signs

The [first classifier](../) often accepted an entire paragraph as one character. We trained the same 68,889 parameters with the same optimizer and 2,200 updates. The only intervention was the negative training material. It now includes rendered passages and paired historical impressions assembled from their source pixels **before** normalizing the image for the network. The 48 × 48 sensor still sees neither the spelling nor a count of the signs.

| Image set | Earlier model | Layout training |
|---|---:|---:|
| Whole single illustrations retained | 506/512 | 501/512 |
| Horizontal illustration pairs mistaken for one | 11/256 | 8/256 |
| Square illustration pairs mistaken for one | 24/256 | 9/256 |
| Historical pairs mistaken for one, horizontal | 3/384 | 1/384 |
| Historical pairs mistaken for one, vertical | 70/384 | 2/384 |
| Paragraphs mistaken for one sign | 426/490 | 5/490 |
| Further book images mistaken for one sign | 946/956 | 0/956 |

On a further set of disjoint historical impressions, the trained sensor kept 256/256 from Hanziyuan, 253/256 from OBIMD and 242/256 from EVOBC. Both orientations of the 384 new two-sign images went to page processing. The old sensor treated 35 of these 768 natural contacts as single. The paired reduction in errors was 4.56 percentage points (95% interval 3.13 to 6.12). Three of 768 squeezed contacts still passed as single. Sending an image on to the page reader does not guarantee two correct crops.

The sensor preserved the full image in all 3,564 direct returns, including 5,417,742 transparent pixels with nonzero colour values. The median time to return one full picture was 1.27 ms, excluding export and readback. Median sensor decisions on the new historical set and the additional book images took 0.44 and 2.66 ms, respectively, on one CPU core. The fit used one RTX 4090 D for 23.47 seconds and allocated up to 3.66 GiB. The sensor adds 279,764 bytes to the 36,127,912 bytes of camera assets.

**The automatic change was declined.** The [decision rule](design.md) required zero collapsed paragraphs. Of the five errors, four were degraded images. The earlier illustrated reader returned 238, 155, 299, 479 and 480 cells for the affected pages (indices 37, 63, 132, 199 and 211). The first page received a single-sign probability of 0.9969. Provisional classification confidence by itself gave little warning.

[Source counts and exclusions](source.json) · [Fit](fit.json) · [Predictions](freeze.json) · [Complete comparisons](result.json)
