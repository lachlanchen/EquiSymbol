# Reading the same sign across hands

The [deployed glyph field](../character/carrier/) separates original ink from a
suggested reading. The underlying [classifier](../transfer/reading/) recovered
3,252 of 7,014 unseen historical calligraphy labels. Its 3,194,368 character
weights account for 66% of its trainable parameters. Both transfer across
hands and the cost of a larger inventory matter for real documents.

## Training sources before measurement

Start from the [488,508 eligible shapes](../character/sources.md). This includes
Hanziyuan, OBIMD, EVOBC, NCCU, GuanGeKai, brush type and ordinary print.
Use the same 24,956 possible character labels. Keep all earlier development
holdouts separate and the raw pictures intact. Obtain original files only
from the following OFL typeface projects. Use their recorded revisions
and retain copyright and licensing statements.

* Yu Ching Sung, [Jason Handwriting 1–9](https://github.com/jasonhandwriting/JasonHandwriting/tree/e488583c07077850aa4a2a6280baa20374cccde2).
  Keep the named faces, omit variants ending in p.
* Wang Li-Yu and Liu Wei-Chen, [ChenYuluoyan 2.0 Thin](https://github.com/Chenyu-otf/chenyuluoyan_thin/tree/6e36815b0bec9f4f948298698d00b27a5f0b65c1).
* ButTaiwan and contributors, [Iansui Regular](https://github.com/ButTaiwan/iansui/tree/9d9a8e68bf1e138dd91e562eeff28d95bca33196).
* LXGW and contributors, Regular from [WenKai](https://github.com/lxgw/LxgwWenKai/tree/f4cc16fa07f7d115135d203065e711d43c3076d3)
  and [WenKai TC](https://github.com/lxgw/LxgwWenKaiTC/tree/dd9464779864a7d3efa7626498b9a39fa880097a).

Use actual encoded glyphs with a nonzero index. Keep the original class
identifier. Exclude incompatible file or license hashes, missing shapes,
repeated placeholders and normalized conflicts. Render a 96 px em on white,
use the same centering and contrast as the deployed 48-pixel camera and
compare the 32 by 32 threshold masks. Exclude any match to an earlier
character training or development shape. For duplicates within the
additions, retain one address in the order above, omitting the whole group
when readings conflict. Report overlaps with evaluation panels only after
sealing new sources. Never inspect classifications to admit a drawing.
Require at least 30,000 new masks and 6,000 original character labels
to study the effect of a broader reference set.

Private storage up to 260 MiB original material, serial network access,
one CPU, 5 GiB, zero swap, up to 45 minutes per phase. No test material
from [STUST](stust/inventory.md), HCSU or JieZi enters any training,
selection or teacher feature extraction. Historical document and
dictionary reserves are unchanged. Public receipts contain the manifest
and counts only. A separate experiment will compare a conventional fit,
more reference styles, a visual teacher and a smaller character dictionary.
Freeze its learning rules and thresholds before extracting features.
