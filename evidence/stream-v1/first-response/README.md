# Time to a first quotation

[Measurement](cost.md) · [Protocol on training data](../../../research/first_response/stages.py) · [Result](stages.json) · [Cost on other printings](../evidence-geometry/)

On 32 **training** examples, the cost of finding the centres of marks exceeded the cost of the contextual language stage. In the two encodings, the two stages together accounted for 48.6% and 45.2% of instrumented time. Even a free contextual reader would leave most of the measured work.

The six-layer Bound model with question-directed optical transfer took 3.75 and 4.75 ms per median original request. Adding timers yielded 3.84 and 4.71 ms. Each of the 64 requests ran five times in each condition, after warm-up. All 640 responses matched their own warm-ups on location, images and spelling, with no change in reported probability.

Times below are microseconds. Shares are ratios of totals. A median column does not add up to a median request. The stages include waiting where the existing execution waits, and launch overhead where the caller pays it. Reading includes uploading the layout and retrieving the winning interval. The geometry timer covers finding the line bands. The centre timer includes preparing and normalizing the per-line image grid.

| Operation | Clean median | Mean | Share | JPEG median | Mean | Share |
|---|---:|---:|---:|---:|---:|---:|
| Render the question | 16 | 18 | 0.4% | 16 | 18 | 0.3% |
| Decode page | 262 | 266 | 6.3% | 821 | 819 | 16.0% |
| Find lines | 180 | 181 | 4.3% | 211 | 215 | 4.2% |
| Find centres, sample grids and gather states | 1147 | 1195 | 28.2% | 1367 | 1444 | 28.3% |
| Match the shape catalogue | 281 | 271 | 6.4% | 285 | 276 | 5.4% |
| Measure runs shared with question | 180 | 189 | 4.5% | 182 | 193 | 3.8% |
| Group into phrases | 140 | 147 | 3.5% | 140 | 148 | 2.9% |
| Read and select an interval | 858 | 865 | 20.4% | 863 | 868 | 17.0% |
| Return the physical interval | 138 | 145 | 3.4% | 142 | 150 | 2.9% |
| Spell the working copy | 34 | 36 | 0.9% | 35 | 36 | 0.7% |
| Other, including fallback inputs | 423 | 928 | 21.9% | 430 | 945 | 18.5% |

Of 64 requests, two invoked the original long-question path, 16 needed an unregistered question glyph and 46 had registered question glyphs throughout. The last category in the table includes the original fallback, optical work on new question glyphs and transfers outside named stages. The benchmark used one core and one RTX 4090 D. It informs the next design. The [held speed and quality results](../evidence-geometry/) remain separate.
