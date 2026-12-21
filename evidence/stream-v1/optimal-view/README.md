# How much of the picture needs a closer look?

[Allocation and proof](allocation.md) · [Test](protocol.md) · [Results](result.json) · [Window check](verified.json) · [Fixed views](../reading-field/)

At the same final image budget, letting the model choose the size of the second view gave an uncertain gain over a fixed rectangle. The paired change was 0.27 (−0.97 to 1.48) percentage points. Variable did not pass all three thresholds for use.

A small crop can resolve a number and lose its heading. A large crop can retain the heading and lose the strokes. In 714 of the 4,096 training cases, no standard rectangle could hold all the annotated answer words. Our [allocation model](allocation.md) chooses the rectangle with the largest expected logarithmic gain in sampling density. For a region covering fraction $a$ of the grid with learned mass $p$, the gain is

$$
p\log(1+512/(384a)).
$$

We searched the grid rectangles with at least two positions along each available dimension, allowing the whole image. On 2,789 of 2,801 validation questions this changed the rectangle and on 666 it changed the response packet. The median view covered 2.20% of the first grid. The [independent check](verified.json) also tested the maximisation on stored model outputs.

## Real answers and time on one RTX 4090 D

Reader | ANLS (%) | Exact | Stopped | s per query | Variable gain, points (95% interval) | Variable extra time in s (95% interval)
---|---:|---:|---:|---:|---:|---:
Field | 75.08 | 1,953 | 2,800 | — | 0.27 (−0.97 to 1.48) | —
Whole | 76.80 | 2,008 | 2,799 | — | −1.46 (−2.91 to 0.02) | —
Variable | 75.34 | 1,962 | 2,797 | 0.428 | — | —
Full 1280 | 79.19 | 2,098 | 2,798 | 0.423 | −3.84 (−5.30 to −2.34) | 0.00486 (−0.00006 to 0.01049)
Full 2560 | 82.92 | 2,227 | 2,799 | 0.845 | −7.57 (−9.00 to −6.11) | −0.417 (−0.423 to −0.411)

Each row covers the same 2,801 questions on 500 images, evaluated as in the [first comparison](../reading-field/). Time is a mean over separate calls in rotating order. The earlier Whole and Field calls shared work across alternatives so they have no entry in the timing columns. Each Variable call includes its first pass to choose a region. It uses up to 384 + 384 + 512 visual positions. The two full readers use a single image. Average recorded positions for Variable, Full 1280 and Full 2560 were 1,230, 1,249, 2,506 respectively.

For a matched-quality speed claim the upper time limit must be negative and the lower ANLS difference must exceed −1 point, both from paired image resampling. Against Full 1280, Variable did not meet both conditions. Against Full 2560, Variable did not meet both conditions. [Timing and recorded views](emit.json) cover this device and procedure only.

## Reading without a crop

The strongest result was a single high-resolution page. Raising the ceiling from 896 to 2,560 positions with the same weights gained 305 exact answers and lost 86. The mean change in ANLS was **+6.11 points** (95% image interval +4.86 to +7.42). From 1,280 to 2,560 the gain was +3.73 points (+2.66 to +4.84). That change delivered 204 new exact answers, lost 75 and added 422 ms per request (418 to 426). These are paired comparisons using every question. The high-resolution reader still missed 574 answers.

Of the 2,367 s of recorded work at the highest resolution, the prompt pass took 1,785 s, preparation took 340 s and writing took 242 s. This leaves a practical reason to reuse the page when answering several questions. The [four example questions](../sightline/table-answers.md) show how a crop can make it easy to read a number but hard to choose its row.

[Which gains require the right question?](../matched-gaze/)
