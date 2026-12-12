# Short strings and historical drawings

The [first isolation check](../isolation/README.md) sent fourteen ordinary strings to the historical reader. All were short groups of Latin letters or digits. We added a [classifier](../../../radial/glyph_script.py) to the frozen encoder. It reads the spatial mean and standard deviation of 320 existing channels at four scales. It can decline a historical reading and return the pixels to the ordinary reader. It cannot change the proposed sign or write a string.

The [fit](fit.json) used 65,536 historical training drawings and 49,152 ordinary examples from the training font atlas. It took 329.7 seconds including feature extraction on one CPU core. The head adds 25,681 parameters and 108,292 bytes to the local research checkpoint. The [development decision](dev.json) took the first threshold on the registered grid, a logit of zero. It retained 10,329 of 10,330 correct sign decisions. All fourteen misrouted strings passed to the line reader, which read all fourteen correctly. The modern panel rose from 1,526 to 1,540 exact readings out of 1,598 inputs. Single signs and Latin groups were the two training classes of interest. The new classifier did not admit any image the preceding model declined.

## Lighting, tilt and focus

The [paired stress check](stress.json) uses a subset of the same development images. Three repeated modern inputs count once. Tilt up to eight degrees, different scale, a light gradient, noise, softened focus and compression were applied to each whole image. No projective transformation or camera was involved.

| Source | Images | Unchanged input, exact | Degraded input, exact | Degraded input called a sign |
|---|---:|---:|---:|---:|
| Hanziyuan | 365 | 252 | 222 | 312 |
| OBIMD | 279 | 241 | 221 | 254 |
| EVOBC | 1,315 | 974 | 887 | 1,160 |
| Modern Latin and digits, single | 62 | 50 | 35 | 0 |
| Modern Latin and digits, group | 253 | 232 | 182 | 0 |
| Modern Han, single | 1,024 | 1,001 | 478 | 0 |
| Modern Han, group | 256 | 254 | 177 | 0 |

Across the 1,959 historical images the head preserved the exact total on both views. Across the 1,595 modern images the head added fourteen exact readings on the untouched originals and one on the degraded versions. False historical readings of degraded modern print fell from two to zero. This left 723 modern failures in the ordinary image path, including 546 single Han characters. The experiment isolates a routing improvement. The size of the remaining error motivates a separate test of image formation.

The [plan](../print-plan.md) precedes the fit. The private records support rechecking all 408 threshold rows and the 3,554 pairs. The held test has yet to be measured at this point.
