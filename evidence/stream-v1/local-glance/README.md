# Reading a Chinese character a second time

A second reader examined uncertain characters at the places where the line reader saw them. It raised the number of exact answers from **142 to 201 out of 904**. Giving it the same observations at shifted positions produced 139 exact answers. The first reader chose the cuts in every condition.

[Design](protocol.md) · [Fit](fit.json) · [Physical observations](read.json) · [Replay](seal.json) · [Results](result.json) · [Independent recount](check.json) · [Proof](../../../research/formal/LocalGlance.lean)

## What the second look changed

Each of 226 stories appeared in two original styles and two additional typefaces. Each presentation asked two pictured questions. These are repeated readings of the same material. The new fonts test a change of print. Long Cang had already been used to select the isolated character reader.

| Print | Questions | Line | Shift | Look | Look correct and located |
| --- | ---: | ---: | ---: | ---: | ---: |
| UKai | 452 | 121 | 120 | 132 | 124 |
| Long Cang | 452 | 21 | 19 | 69 | 69 |
| ZCOOL QingKe HuangYou | 452 | 0 | 0 | 0 | 0 |
| ZCOOL XiaoWei | 452 | 38 | 35 | 93 | 93 |

On the original pair, Look recovered 68 answers that Line missed and lost nine. The net change was +6.53 percentage points (95% interval +4.54 to +8.63). Exact answers with the right location rose from 134 to 193. Replacing the story with a different one left just one exact answer. Only 26 of 452 intact sessions answered both questions correctly.

On the additional pair the net change was +6.08 points (+4.31 to +7.85). **All of this gain came from XiaoWei.** Six attempts per reader there failed to produce a reply and count as misses. QingKe HuangYou produced replies to all 452 questions and got none exactly right. Its edit rate was 61.1%, compared with 10.1% in XiaoWei. The two fonts needed ordinary fallback on 134 and 980 of 47,976 cells respectively. Intervals use 10,000 paired bootstrap draws of whole stories.

On a separate earlier set of 512 Chinese questions presented as images, Line and Look scored 95 and 113. On the 512 English and 512 Chinese questions typed alongside ordinary print they scored the same totals, 327 and 175 respectively.

## Training and cost

The [calibration](../../../research/local_glance/fit.py) learned one strength from 61,200 positions. With the resulting weight of 1.25, errors on another 20,589 positions fell from 244 to 102. The line camera, context predictor, isolated character recognizer and answer reader all retained their previous weights.

For the original story pair, the reader checked 49,457 crops across 1,356 pictures. The extra visual pass took 71.5 seconds on one CPU core. The additional fonts required 65,289 crops and 96.2 seconds. The calibration ran in 112.5 seconds. Collecting all three conditions and their traces took 2,049 seconds. The [recount](../../../research/local_glance/check.py) covered all 12,744 attempts, including 18 unavailable replies. The model passed the registered criteria for an optional application trial. Its absolute accuracy remains low.

## Try the reader

On the training workstation run `ilm-glance`. Load the [pictured passage](reader/desktop/long/page.png) and the [first pictured question](reader/desktop/long/first.png). Select **Read and answer**. Check the highlighted characters against the print. Try the [second question](reader/desktop/long/second.png), then choose **Use as passage** to put the answer back into the reader. Keep the terminal open during the session.

![The selected marks 七点 and their location in the original page](reader/desktop/long/first-screen.png)

The example comes from the project's [Chinese introduction](../../../i18n/README.zh-Hans.md). It mentions a model used in earlier work. This reader ran locally on the CPU with no external model. It returned [七点](reader/desktop/long/first-paragraph.png) and [中文](reader/desktop/long/second-paragraph.png) in three styles. Download the [second native answer](reader/desktop/long/second.eqg) to keep the marks.

The [browser check](reader/result.json) repeated eight archived questions per layout, including both original and additional font pairs. All outputs matched the saved decisions. A further nine calls per layout read the introduction and reused each second answer. In all six reuses the incoming page packet matched the previous answer. Desktop and phone results agreed. Chromium emulated the phone layout. The example checks the interface and carries no weight in the accuracy table.

## A crop can contain the right mark and carry the wrong name

In QingKe HuangYou, the ratio of recognized marks to printed marks was 0.992, yet 22,785 of 37,940 Han characters on the passages failed a stricter local test. For each printed character we placed a point at the centre of its drawn box. A success required one predicted crop containing that centre alone and carrying the exact character. We checked the assignment in both directions on the archived pages.

| Style | Han centres on completed pages | Isolated, correct | Isolated, other name | Isolated, unnamed | Shared or missing |
|---|---:|---:|---:|---:|---:|
| UKai | 37,940 | 36,403 | 431 | 1 | 1,105 |
| Long Cang | 37,940 | 33,945 | 3,635 | 3 | 357 |
| XiaoWei | 37,416 | 34,160 | 2,607 | 612 | 37 |
| QingKe HuangYou | 37,940 | 15,155 | 22,029 | 94 | 662 |

Each passage counts once. Three XiaoWei pages with 524 further Han characters had no reading. On the question images, only 1,744 of 4,464 Han characters passed in QingKe HuangYou. Of the 22,785 failures on its passages, 22,123 (97.1%) were isolated by the centre test. A rectangle containing one centre can still clip a stroke or include a neighbour's ink. The predominance of wrong names motivates testing transfer across drawing styles. The [diagnostic plan](centres.md) and [two-way recount](centres.json) use the same pages as the answer comparison.

## When the spelling fails

Across these pictures, 4,024 isolated Han characters in questions were read incorrectly. In 2,716 cases the page camera also isolated at least one occurrence of the right character. [Matching a 16 × 16 binary pattern](finding-signs.md) found 1,582 of them without false links. Matching the proposed names recovered 501 under the same rule. On the larger set including correctly read queries, matching names covered more occurrences. This comparison looks for the same sign within a typeface. It leaves all the original answers unchanged.
