# Reading an early Chinese form from its pixels

An [image classifier](fit.json) chose the catalogued character on 10,254 of 13,701 held drawings (74.8%). Matching the closest binary image in the training collection recovered 5,825 (42.5%). The [split](../heritage-plan.md) separates normalised binary **shapes**. Many distinct drawings represent the same character. The numbers describe agreement with catalogue labels. Individual historical readings can be disputed.

| Image collection | Held | Nearest | Learned | In first five | Accepted | Correct among accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hanziyuan | 2,514 | 877 | 1,711 | 2,016 | 2,334 | 1,689 |
| OBIMD | 1,967 | 1,217 | 1,741 | 1,886 | 1,962 | 1,738 |
| EVOBC | 9,220 | 3,731 | 6,802 | 7,656 | 8,574 | 6,723 |
| All | 13,701 | 5,825 | 10,254 | 11,558 | 12,870 | 10,150 |

The joint threshold 0.056, fixed on [development](dev.md), covered 93.9% with 78.9% correct among those accepted. The period or collection label agreed for 12,370 of 13,700 labelled images. One drawing had no unique such label.

## Where a character code loses information

For 272 held drawings the correct character had no historical training example. The classifier assigned an accepted **wrong** label to 131 of them. All 272 missed even within five suggestions. A printed label or a confidence score cannot replace a drawing. The [intermediate stream](../impressions/README.md) therefore retains physical images, and can return them without committing to any code.

A separate failure occurs on longer inputs. In isolation this threshold treated 2 of 1,086 modern single characters, 8 of 512 groups, 54 of 717 lines, 19 of 180 typeset layouts and 85 of 149 original pages as old signs. Whole pages require [routing](../routing-plan.md) before a character decision.

The [held report](test.json) binds the local predictions and grades. A separate [question panel](../history/plan.md) tests whether the system can actually answer with historical forms. Its [roster](../history/sources.json) is fixed before generation. Success on a single-image label alone supplies no evidence of an explanation or a dated sequence.
