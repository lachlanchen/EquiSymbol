# How much does a group boundary change an answer?

A reader sees the same question and the same printed passage four times. Only the starting point of its four-glyph groups changes. With a different group origin at each training step, the reader gave more answers that were **correct at all four origins**. It also repeated more errors. The evidence supports greater stability. The [single-reading accuracy criterion](protocol.md) failed, so the default weights stay in place.

Both models have 381,666 learned parameters. The [More control](../parallel/) and [Lanes](fit.json) used the same initial weights, questions, order, visual forms and 14,830 optimizer steps. The candidate sampled four starting points without replacement in each set of four steps. At ordinary inference both used the same starting point. They return a strip of original pictures at the chosen passage location.

## Correct answers and consistent errors

Each cell shows More → Lanes. MLQA rows use the designated current panels. The DRCD row uses development articles. The three rows contain 374, 529 and 125 distinct article units. They are repeated development questions. The [full comparison](result.json) includes the other printings, screened subsets, earlier panels, erased questions and probability losses.

| Panel | Questions | Correct once | Correct at every origin | Changing answer | Same wrong answer four times | Correct after averaging |
|---|---:|---:|---:|---:|---:|---:|
| MLQA English |374|118 → 130|54 → 82|285 → 216|35 → 76|129 → 139|
| MLQA Chinese |529|36 → 40|6 → 15|476 → 420|47 → 94|47 → 39|
| DRCD |606|258 → 268|133 → 171|424 → 352|55 → 91|279 → 291|

For example, on Chinese MLQA, 56 more questions had the same answer under all four groupings. Nine of the additional consistent answers were correct on net. The other 47 were consistent misses. When just one ordinary reading counts, 21 questions improved and 17 regressed. Requiring only agreement would have overstated the change.

Paired article bootstrap intervals use 10,000 draws. Values are changes in percentage points, with positive values favouring the candidate. These intervals describe variation among articles given the two fixed fits. An exact hit requires both the correct location and its original pixels.

| Panel | Single reading, 95% interval | Correct at all four, 95% interval | Fewer changes, 95% interval |
|---|---:|---:|---:|
| MLQA English |−0.27 to +6.68|+4.28 to +10.70|+13.64 to +23.53|
| MLQA Chinese |−1.51 to +3.02|+0.57 to +3.02|+6.99 to +14.18|
| DRCD |−1.17 to +4.54|+3.85 to +8.79|+7.67 to +15.90|

## Inference cost

Averaging uses all four evaluations of the same network. It increased accuracy on English and DRCD, but lost one correct Chinese MLQA answer relative to Lanes alone. Of the 13,504 model and request combinations in the [prediction archive](freeze.json), [1,200](audit.json) had a strict [certificate](math.md) after three votes. No pass was skipped in timing.

| Hardware | More once | Lanes once | More averaged | Lanes averaged |
|---|---:|---:|---:|---:|
| [One CPU core](cpu.json) |7.34 ms|7.73 ms|26.07 ms|25.90 ms|
| [RTX 4090 D](cuda.json) |5.72 ms|5.42 ms|12.37 ms|12.96 ms|

Each figure divides the median of eight warm sweeps by 96 single requests, 32 per primary panel. All methods matched all 96 archived locations and pictures on each device. The original CPU process completed the sweeps and wrote the ledger, then failed a comparison of Python tuples with JSON lists. The [readback](../../../../../research/recount_lane_clock.py) checks the original ledger against every request, including order, repeated outputs and each sweep duration. It retains all measurements. The [timing program](../../../../../research/time_stream_lanes.py) now stores lists before comparing. The [use instructions](readout.md) separate single and averaged inference.

The training and evaluation sources follow the [paired-print allocation](../parallel/inputs.md). The Delta Reading Comprehension Dataset is adapted from Wikipedia by Delta Electronics and distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
