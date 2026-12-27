# Identifying a grid is easier than improving the answer

The reader recognised square spacing in 2,048 of 2,048 printed CMMLU questions. Each of 512 questions appeared twice on a clean grid and twice on a degraded grid. Transposing those images led to **zero** changes in the wrong orientation. On ordinary print the decision was positive in 34 of 1,024 cases. For 2,096 distinct photographs the method changed ten images. The separate transpose count was two.

The language endpoint asks how many of the 512 questions the same 8B model answered correctly in **both** alternative orders. Each subject supplied 64 questions. The grid result averages two paired comparisons. It increased by 1.37 percentage points relative to keeping the old spacing (95% interval −1.07 to +3.71) and by 0.39 points relative to the earlier learned classifier (−0.98 to +1.76). Neither interval establishes a gain. The new method remains experimental.

| Layout | Original | Space all | Earlier detector | Two axes | Wins / losses over original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Square | 305 | 307 | 308 | 307 | 33 / 31 |
| Degraded | 278 | 290 | 285 | 290 | 44 / 32 |
| Proportional | 291 | 295 | 290 | 292 | 2 / 1 |

The two grid responses agreed with applying the spacing rule unconditionally. On the degraded grid 32 positive decisions made no change to pixels. The difference of effects between degraded and clean print was 1.95 points (−2.15 to +6.25). The gain could depend on layout, but these data cannot resolve that interaction. With direct text, 375 questions were correct in both orders. The extra spacing uses more visual positions on the two grids, 452,695 against 360,208 for unchanged spacing and 426,477 for the earlier detector.

## Reproduce the optical step

The [training receipt](fit.json) records 2,460 updates of 5,498 parameters. Paired views teach the hidden representation to track the same layout under degradation. The [transpose constraint](theory.md) uses exactly the same weights twice. Image features carry no answer labels. To obtain the decision and a reversible candidate view from an RGB image, run the following from the repository root.

```python
from PIL import Image
from equisymbol.visual_dialogue.ordered_axes import Model

detector = Model.load("models/glyph-stream/ordered-axes/view.npz",
                      "a1c42a4e334a4fa82d07cd39cee8c34a30809d24735a8d164c7323c99bc3d305")
view, inverse, decision = detector.read(Image.open("page.png").convert("RGB"))
print(decision)
```

The [design](protocol.md) and [implementation](method.md) preceded assessment. Four duplicates and 16 oversize images were excluded from the photo check. See the [photo census](photos.json), [preparation](data.json), [joint execution](write.json), [48 repeated readings](replay.json), [sealed outputs](sealed.json), [question and subject results](result.json), and [independent recount](recount.json). Reusing a reading of identical pixels saves calls. It prevents assigning the total time and board energy to any single policy. The underlying model and exam content retain their original terms. The individual benchmark questions and replies stay local.
