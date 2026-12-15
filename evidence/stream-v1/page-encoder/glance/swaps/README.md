# Can a question recover a drawing after two pictures exchange places?

An English or Chinese question points into a pictured passage. The answer itself may have no reading in the character table. Put one drawing in place of each of two short answers. Now exchange the drawings, keeping the two questions unchanged. Success requires returning both original bitmaps in their new roles on both pages.

The [earlier reader](../) changed its selection between questions on both layouts in 89 of 93 eligible cases. It recovered all four answers in none. Training with picture exchanges raised complete recovery to 15 or 17 of 93, depending on how the four losses were combined. The result falls well below the predeclared majority criterion. The gain over ordinary repeated text practice transfers to [four unfamiliar drawings with two distractors](rotation/), mainly on English text.

## Equal training and unmodified inference

The [design](design.md), [loss](objective.md), [training data](sources.json), [schedule](schedule.json) and [model settings](jobs.json) precede the fit. Each arm continued from the same 381,666-parameter reader with 8,192 updates, four packets per update and four presentations per packet. Half the packets were ordinary two-question pages seen twice. In the other half the control repeated that procedure. The intervention replaced whole answers, their initial cells, one answer cell or outside marks. In each intervention packet one view exchanged the two marks.

| Loss on intervention packets | All four correct | Erased question | All 180, counting unsupported as misses | Training run, seconds |
|---|---:|---:|---:|---:|
| Original checkpoint | 0/93 | 0/93 | 0/180 | — |
| [Repeated text](repeat.json) | 0/93 | 0/93 | 0/180 | 124.46 |
| [Mean of four losses](mean.json) | 15/93 | 1/93 | 15/180 | 124.10 |
| [Largest of four losses](worst.json) | 17/93 | 1/93 | 17/180 | 144.24 |

With the largest loss the successes comprise 5 of 11 English same-passage cases, 10 of 18 English separate-passage cases and 2 of 64 Chinese separate-passage cases. The mean loss achieved 6, 8 and 1 respectively. The clean-text control had zero successes in each group. The maximum gained four over the mean and lost two. Their paired difference was +2.15 percentage points (95% interval −3.23 to +7.53). Training with the mean gained 16.13 points over repeated text (+8.60 to +23.66). Resampling covered 10,000 draws of the 93 cases. Cases may reuse article families. The [results](result.json) include the unchanged-text and transfer checks. All three continuations met the registered text-retention floor. The paired estimates on ordinary reading all include zero.

Each fit used a single RTX 4090 D, 1,737,967,104 peak allocated device bytes and zero swap. Timing is process work within the reported wall interval. All three retain the same sensor, address code and output width limit. The terminal parameters occupy 1,529,632 bytes per arm. An [independent replay](verification.json) checked 24,270 actions and 822,970,962 legal scores against the [recorded outputs](freeze.json). No candidate has replaced the ordinary reader.

## Read from two unlabelled streams

With two `radial.stream_folio.Folio` objects called `question` and `passage`, run this from the repository root. A selection consists of source pixels and their interval. Projecting a sign onto a text vocabulary is optional.

```python
from radial.stream_swaps_reader import load

model = load(
    "worst",
    "e450075c77eaff097805805de5ced771d63cc93daf1318c4c824571604b984ec",
    weights="models/glyph-stream/swaps/worst.safetensors",
)
answer = model.select(question.strip_labels(), passage.strip_labels())
print(answer.start, answer.stop)
with open("selection.png", "wb") as fp:
    fp.write(answer.pictures.framed())
```

[Three terminal weight files](../../../../../models/glyph-stream/swaps/) accompany the fit records. The experiment measures recovery of anonymous images, including the ability to move the selected answer when its shape changes. It does not establish a translation or historical interpretation for an unnamed shape.
