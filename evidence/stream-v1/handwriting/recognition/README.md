# Which drawings help a model read a new hand?

A reader trained on more typefaces identified **31,971 of 55,514**
handwritten characters in the [STUST test](stust/inventory.md). Repeating
the same characters from the original collection identified 25,941.
Adding visual similarity targets from a frozen Qwen encoder to the
new faces identified 31,744. The extra faces helped here. Teacher
similarities gave no further top-one gain.

## First choices, including uncertain ones

All columns give exact counts. Only STUST was new to this comparison.
Bei and Tie are the earlier [calligraphy transfer](../transfer/reading/)
sets. The historical column includes earlier images from the evolution
collections. The effect of additional typefaces depends on the material.

| Training | STUST / 55,514 | Bei / 3,235 | Tie / 3,779 | Historical / 13,701 |
| --- | ---: | ---: | ---: | ---: |
| Earlier reader | 23,042 | 1,384 | 1,868 | 10,056 |
| Repeated examples | 25,941 | 1,406 | 1,870 | 9,973 |
| Added faces | 31,971 | 1,392 | 1,911 | 9,954 |
| Added faces and visual teacher | 31,744 | 1,377 | 1,892 | 9,780 |
| Direct dictionary conversion | 31,403 | 1,395 | 1,874 | 9,827 |
| Further dense training | 31,442 | 1,388 | 1,907 | 9,915 |
| Further training with a two-stage dictionary | 38,283 | 1,378 | 1,878 | 9,971 |

Under the [paired design](plan.md), the new faces gained 6,535 readings
and lost 505 against repetition on STUST. The difference of 10.86 percentage
points had 95% intervals of 10.34 to 11.34 by writer ID and 10.52 to
11.20 by character. With the teacher, 2,756 additional readings were
right and 2,983 became wrong (−0.41 points, −1.52 to +0.80 by writer
ID and −0.74 to −0.07 by character). The teacher did place more right
answers among the top five, 40,064 versus 38,953. These are fixed
fits and marginal intervals. There are only six writer IDs.

The [original intervention](freeze.json) exchanges a recording with
the next distinct mask in file order. An [audit after scoring](neighbours.json)
found that **42,452 of the 55,514 donors had the same character label**.
This explains why 23,301 answers remained correct with the exchange for
the added-faces reader. On the 13,062 rows where the donor name differed,
that reader got 7,041 right on the original and 48 on the donor.
[All seven output ledgers](result.json) cover 76,252 inputs each.
The [separate recount](verification.json) recovered 533,764 decisions
and 84 paired intervals. Images, labels and individual replies stay local.

[A later comparison](path/) kept the same three-stage address table
and selected the midpoint of two sets of weights on calibration.
It met all nine requirements for an optional reader, with 33,792
correct on STUST. The package is 2.45 times smaller than Faces.

## When a smaller table helped

The [two-stage representation](dictionary.md) reduced 12,777,472 bytes
of FP32 character keys to 262,144 bytes of atoms and 798,592 bytes of
indices. Storage for this table fell 12.05-fold. The **whole reader**
fell from 19,244,240 to 7,527,304 checkpoint bytes (2.56-fold).
It has 1,675,054 continuous parameters, versus 4,803,886. Counting each
discrete address once gives 2,473,646 learned entries. The separate
language backbone keeps its own [79,524,480 parameters](../../assistant/).
Orthogonal coding preserves the score geometry. Parameter savings come
from sharing.

Direct conversion lost 568 first choices on STUST. After 12,288
matched updates with the same teacher and draws, the smaller model
gained **6,841 over the dense continuation** (12.32 points, 9.99 to
15.20 by writer ID and 11.88 to 12.78 by character). All six ID groups
gained. Conversely, the smaller model lost 10 readings on Bei and
29 on Tie. Its history gain was 56.

The [calibration decision](option.json) preceded those measurements.
The smaller continuation fell from 1,551 to 1,514 on 2,292 development
handwriting samples compared with the dense continuation. The largest
allowed loss was 34. It remains experimental. The fixed
[profile release](profiles.json) contains the parent and added-faces
reader. The latter accepted 16,806 STUST readings at its 0.57 threshold.
Of those, 16,272 (96.8%) were right. At the same threshold, 1,016
of 1,745 accepted Bei readings were right. An accepted hypothesis
must remain distinct from source evidence.

## Reading the intermediate layer

Use the following command on the research host with the private assets.
The reader returns the input as an image, a portable visual activation
and a separate proposed reading. A reader-free machine can still
[recover the pixels](../../desk/reading-room/).

```sh
python -m radial.stream_ink_profile input.png --out-dir reading \
  --camera .local/stream-v1/handwriting/recognition/profiles/faces/reader.json \
  94a06ab9036d1b5768872a71d094707a6f83586718e797e9673d3b57858af7f7
python -m radial.stream_ink_profile reading/layer.eqv --out-dir original
```

For each reader the [CPU replay](camera.json) verified the first 16
images from each collection, plus a separate blank and a new transparent
mark. Top-five orders and acceptance matched all 64 original GPU calls
for each reader. Editing and undoing a reading recovered the original
activation. With the added faces the median CPU time was 19.76 ms per
image in a warm recognition pass and 2.21 seconds for a fresh CLI call.

## Training cost and sources

[117,677 additional shapes](additional.json) join 488,508 earlier
examples. The [source description](material.md) lists the fonts,
manuscripts, printed words, EVOBC, OBIMD and Hanziyuan contributions.
Each [continuation](fit.json) used 32,768 updates and 14,680,064
single-glyph exposures, plus group detection. On one RTX 4090 D
[repetition](repeat.json), [new faces](faces.json) and [teacher
similarity](vision.json) took 378, 378 and 399 seconds in their respective
fit phases. The first process completed the first two and stopped before
the third when a weight path conflicted with the saved teacher features.
[Recovery](separation.json) kept the verified assets and ran only
the missing fit. The summary process time covers the last invocation.
The [406,957,056-parameter vision teacher](teacher.json) took an additional
121 seconds, peaking at 10.48 GB of device allocations. It processed
606,185 training images and supplied no text. The [two subsequent
continuations](packing.json) took another [173](dense.json) and
[192](refit.json) seconds.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
Use is limited to noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
