# Reading beside an accepted drawing

The [local rule](design.md) recovered 23 additional close drawings on 478 previously examined positive settings and added no alarm on the 478 ordinary-print twins. All 23 additions matched cleanly. A different control, lowering the score threshold across the page, attained slightly higher F1. The local rule therefore **missed its selection criterion**. The original detector remains the default.

| Policy | Drawings recovered out of 806 | Close out of 153 | First close occurrences out of 48 | Alarms on twins | Complete positive settings | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 725 | 80 | 27 | 0 | 429 | .9471 |
| Lower everywhere | 769 | 116 | 39 | 8 | 444 | .9643 |
| Lower beside an accepted mark | 748 | 103 | 33 | 0 | 445 | .9627 |

The paired 95% interval for the change in clean close recall against the original was +8.55 to +25.46 percentage points, resampling the 88 source files. Earlier failures on these same pages informed the rule. These are exploratory measurements on rendered print.

### Costs beyond the main panel

Across all 1,932 settings, the local rule added 35 regions. The extra match beyond the main panel came from the preceding mixed-language study. None of the 11 other additions in the serif, sans and binary English views recovered an extra target. English serif F1 went from .8453 to .8390. Lowering everywhere added 3,916 regions overall and on a separate set of 288 ordinary passages raised the number of pages with spurious drawings from 9 to 205. The local rule left that count at 9. A page with no original region cannot acquire one under this rule. Consequently an isolated drawing below threshold with no strong companion is still lost.

### Verification

The [selection](freeze.json) uses the original frozen candidate scores. It requires no fitting or new network pass. The [full count](result.json) keeps the six panels separate. The [independent replay](replay.json) enumerates neighbours without the runtime index, checks the original proposals and all 11,592 assignments, and recomputes the paired limits. All three checks use one CPU core. The original inputs and pixel packets stay local.
