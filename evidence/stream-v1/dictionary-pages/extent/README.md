# Finding a definition on the printed page

A detector that predicts separate boxes for long and short explanations **improved the fit of the box**. It located fewer definitions under the original success criterion. We kept the [original page reader](../) in the running dictionary.

A question names one heading on an entire, unmarked page. An answer must select its row, return a rectangle and overlap the indexed explanation by at least 50% intersection over union. The [new detector](comparison.md) adds 645 parameters to the original 509,449. It predicts whether the indexed explanation is short, using a threshold of 24 pixels at a page height of 1,024. One of two regressors then supplies the edges.

## Which cases changed?

We partitioned the original 443 training pages five ways within each of two volumes. We assigned seven of ten rank classes to training, one to calibration and two to assessment in each fold. Rounding and the requirement for two eligible headings on a held page left 379 distinct assessment pages with 1,890 eligible headings. Each name appears once in the original inventory for this study. Each heading was queried as text, a photograph in another typeface and an anonymous stream of glyphs. The same page also received matched queries for absent headings. These books were familiar from earlier experiments.

| Query | Volume | Headings | One box | Conditional | Accessible with a perfect choice among conditional proposals |
|---|---|---:|---:|---:|---:|
| Typed | Roots | 871 | 664 | 662 | 665 |
| Image | Roots | 871 | 660 | 658 | 665 |
| Glyphs | Roots | 871 | 663 | 661 | 665 |
| Typed | Affixes | 1,019 | 954 | 938 | 939 |
| Image | Affixes | 1,019 | 947 | 931 | 939 |
| Glyphs | Affixes | 1,019 | 954 | 936 | 939 |

Both detectors accepted nine of 5,670 queries for absent headings. All nine were in the affix book. Average overlap over all present queries rose from 0.788 to 0.806. The number of correct boxes at 70% overlap rose from 4,489 to 4,755, while at 50% the count fell from 4,842 to 4,788. There were 200 gains and 254 losses. In percentage points the change at 50% was −0.23 for roots (95% interval −2.60 to 2.09), −1.57 for affixes (−3.01 to −0.37) and −0.95 pooled (−2.26 to 0.33). We resampled complete pages 10,000 times within volume and fold. These intervals condition on the fitted models and their shared training material.

| Approximate height | Questions | One box | Conditional | One box at lower proposal threshold | Conditional at lower threshold |
|---|---:|---:|---:|---:|---:|
| Roots, short | 930 | 467 | 493 | 542 | 604 |
| Roots, long | 1,683 | 1,520 | 1,488 | 1,547 | 1,507 |
| Affixes, short | 159 | 3 | 0 | 6 | 3 |
| Affixes, long | 2,898 | 2,852 | 2,807 | 2,870 | 2,833 |

The lower proposal threshold of 0.001 admitted extra candidate regions. It raised the total for the conditional reader to 4,947 and that of the original detector to 4,965. The [primary comparison](plan.md) used 0.03 in both models. It failed all three superiority requirements. The short entries in the affix volume remain a serious limitation. The [separate margin study](margins/) asks what happens to the strokes after an entry has been selected.

Across five folds each detector trained for 30,000 updates and the five word matchers for 40,000 updates. The training loops took 318.2 seconds for the one-box networks, 332.2 for the conditional networks and 430.0 for the matchers. All five jobs together took 1,102.7 seconds on one RTX 4090 D, with at most 787,729,408 bytes allocated on the card per job.

[Enrollment](reservation.json) · [Schedule](schedule.json) · [Calibration](cutoffs.json) · [Frozen assessment](test-freeze.json) · [Complete results](result.json) · [Independent check of 35,612 assessment PNGs](recount.json) · [Decision](release.json)
