# A plane of illumination improves the optical input

The [light correction](../../../radial/glyph_light.py) estimates paper intensity in an 8 × 8 grid. A linear fit trims large residuals from dark strokes. It subtracts the estimated background only when the slope and spatial agreement support that change. The algorithm fits three numbers per image. The system learns no new weights and receives no crop or orientation hint.

| Development view | Inputs | Before, exact | After, exact | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Degraded modern print | 1,595 | 872 | 1,102 | 248 | 18 |
| Degraded historical signs | 1,959 | 1,330 | 1,413 | 103 | 20 |
| Original modern print | 1,595 | 1,537 | 1,537 | 0 | 0 |
| Original historical signs | 1,959 | 1,467 | 1,467 | 0 | 0 |

The [paired experiment](dev.json) used exactly the [previous simulated capture bytes](../script/stress.json). It recovered 143 more modern single Han characters, 47 more short Han groups, 35 more short Latin or digit strings and five more isolated Latin letters or digits. Modern exact accuracy improved by 14.4 percentage points and historical accuracy by 4.2 points. Tilt, blur and lighting were applied together. The comparison measures the benefit of this correction under the combined perturbation.

Only five of the 728 other development lines and one of 156 original pages changed any pixel. Reprocessing those six gave one exact line and one matching page area with either input. None of the other 180 typeset pages changed. All 15,305 unperturbed sign and modern type examples bypassed correction. These observations meet the [selection rule](../light-plan.md). Single modern Han remained the weakest group under degradation, with 621 of 1,024 exact.

The [replay](../../../research/check_stream_light.py) verifies each source and the degraded image address. The replay took 125.44 seconds including file checks under a one-core limit with a 4 GiB memory ceiling and swap disabled.
