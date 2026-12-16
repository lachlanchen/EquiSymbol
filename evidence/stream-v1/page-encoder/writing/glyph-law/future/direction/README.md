# The forecast distinguishes supplied openings slightly better after projection

An eight-action forecast at the beginning of a translation had an average cosine of **0.6555** to the teacher's change of state. Even pointing straight back from the initial state gave **0.5309**. Comparing two possible continuations of the same prompt showed how little of the former score distinguished the expected marks.

We tested all 2,048 prompts. The model saw the page and the beginning signal. In two separate passes the teacher received the first eight reference marks or the first eight marks of the neighbouring translation. We kept each mark as a separate drawing. The teacher's starting states were identical in all comparisons. We used no ending score or search.

## A negative raw margin and a positive residual

Write $u$ for the unit forecast, $a$ for the initial teacher direction and $b$ for the normalized difference between the two later teacher states, true minus neighbour. The [registered comparison](protocol.md) separates the projection along the starting state.

$$u^\top b=(u^\top a)(a^\top b)+\big(u-(u^\top a)a\big)^\top b.$$

The mean raw margin for Ahead was **−0.00188**, with interval −0.00441 to +0.00062. The parallel term averaged −0.00390. Removing that term left a small positive margin. We kept the magnitude of the residual. A predictor that only repeats or reverses the starting direction receives zero.

| Residual margin | OPUS en | OPUS zh | FLORES en | FLORES zh | Mean | Paired 95% interval |
|:---|---:|---:|---:|---:|---:|---:|
| Ahead | +0.01016 | +0.00312 | +0.00173 | −0.00691 | +0.00203 | +0.00039 to +0.00365 |
| Detached | +0.00439 | +0.00105 | +0.00029 | −0.00859 | −0.00072 | −0.00236 to +0.00090 |
| Displaced | −0.01157 | −0.01841 | −0.00264 | −0.02108 | −0.01342 | −0.01600 to −0.01082 |
| Ahead minus Detached | +0.00577 | +0.00207 | +0.00144 | +0.00168 | +0.00274 | +0.00231 to +0.00318 |
| Ahead minus Displaced | +0.02173 | +0.02153 | +0.00437 | +0.01417 | +0.01545 | +0.01260 to +0.01827 |

All 256 reciprocal pairs qualified in each group. Each bootstrap draw kept the reciprocals, both languages and all three forecasts together. Across 10,000 draws, the three required lower bounds for the equal-weight mean exceeded zero. There were no zero directions. Individual Ahead margins favoured the reference on 285, 268, 265 and 238 of 512 prompts in table order. They favoured the neighbour on the other 992 prompts, with no ties. For FLORES into Chinese the mean itself was negative (−0.00998 to −0.00383).

The prediction gradient therefore changed the internal comparison in the intended direction on average. It could reflect topic, length, script or likely wording. The teacher already knew the page when it received the supplied history. The effect measures geometric alignment to that history. It did not establish a gain in [free translation](../translation.md) or preserve [the other tasks](../retention/).

## Verification

We restored the terminal forecast heads from the three training snapshots. On the first eligible pair in each group the native draw history also matched the public feedback path. A [separate calculation](recount.json) reproduced the [measured margins](result.json) to within $3.34\times10^{-16}$. Maximum error in the additive decomposition was $8.33\times10^{-17}$. The first pass took 510 seconds on one CPU core with peak group memory 2.94 GiB and zero swap. The deployed writer carries no forecast head.
