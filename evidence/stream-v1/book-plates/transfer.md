# An image can survive a missing character

For a reader unfamiliar with an old script, the mark may be the useful part of a reply. [The visual intermediate](../../../radial/stream_tape.py) carries a printed sentence and scanned shapes together. Consider a sentence that contains two instances of the same unfamiliar sign. The receiver gets a single copy of the original RGBA rectangle and two addresses among the sentence's other symbols. The copy belongs to that particular exchange. It costs four bytes per source pixel before compression. Enlarging the permanent language vocabulary is unnecessary.

A [camera branch](../../../radial/stream_book_camera.py) estimates the type and orientation of the page, finds its drawings and links printed labels to the relevant shapes. It preserves the original page and all detected drawings, including those outside a recognized column. The proposed heading belongs to the column. It does not assign the same Unicode character to every variant. The [whole-label reader](stages/README.md) supplies provisional captions. The separate spelling estimates and raw print are available for inspection. The [verifier experiment](stages/agreement/README.md) added false readings.

## Use

With a local language release and the [six additional assets](mount.json) installed, this is the complete book-to-image input path. No page number, rectangle or transcription enters the model.

```python
from pathlib import Path
from radial.stream_unified import Model

model, card = Model.load(card_path, books=True)
try:
    seen = model.see(Path("scan.png").read_bytes()).seen
    tape = model.joint.encode(seen.folio)
    assert model.see(tape).seen.folio.fingerprint == seen.folio.fingerprint
    for i, frame in enumerate(seen.folio.pages()):
        Path(f"shapes-{i}.png").write_bytes(frame)
finally:
    model.close()
```

The [unified interface](../../../radial/stream_unified.py) also accepts typed text, unmarked photos, lossless frame images and a modified sequence of cells. Selecting a subsequence and reordering it is supported. An answer's `visual` field exposes its complete sequence. For pure image use, export its pages or read each original rectangle. `projection` is an optional display. An object replacement character in this display cannot carry a drawing. The local image bank is indispensable. A hash checks integrity against a known record and does not authenticate a third-party sender.

## What changed and what was measured

The [integration replay](mount-replay.json) ran the camera and wire through the 8,192-step language package. Its reading controls cover 24, 31 and 39 previously studied pages. One page still went to the ordinary reader. On the 93 accepted pages the system reproduced **636 original drawings**, their label decisions and the column rankings. It transmitted the drawings without metadata, mixed them with English and Chinese text, reversed the order and repeated isolated positions. Every returned cell agreed in shape and bytes. The 636 include imperfect crops. This is an exact transport test with explicit indices. It cannot grade the choice of a sign in response to a question.

The illustrated-page extension adds 182,583 fitted numbers and 755,168 bytes of weights and settings to the existing camera. Its two privately trained visual states and the source scans stay on the workstation. The median time to turn an accepted scan and question into a query was 0.492 s on one CPU core, excluding file decoding, model restore and language generation. [Assembly check](../../../research/mount_stream_books.py) · [Replay program](../../../research/audit_stream_unified.py).

### Skipping unlikely letters

For one isolated letter, a legal CTC path is blank before and after a single run of one label. Divide by the common all-blank mass. Let $o_t$ be the odds of a group against blank, $w_{tj}$ the conditional probability of letter $j$ in that group. The active-run recurrence is $R_{tj}=o_t w_{tj}(1+R_{t-1,j})$. Starting at zero, the cheaper recurrence $U_t=o_t(1+U_{t-1})$ bounds $\sum_j R_{tj}$ at every frame. Summing over time bounds the entire group, even when its preferred letter changes. With explored mass $Z$, peak $m$ and sum of remaining group bounds $B$, the winner's conditional probability lies in $[m/(Z+B),m/Z]$ once every remaining group bound is strictly below $m$.

The [formal proof](../../../research/formal/StreamInk.lean) establishes the recurrence and bounds over the reals. [Seven declarations](../theory/ink.json) passed the Lean 4.12 audit. The numerical implementation uses floating point. On the 1,358 actual printed glyphs the winning letter was identical to full evaluation of all 22,528 possibilities under both the deployed dense head and a separate double-precision forward calculation. The largest excursion of a double-precision probability outside its computed interval was $4.45\times10^{-16}$ rounded up. Mean groups opened were 5.68 of 176. Four alternating passes on the same precomputed features took a median 0.441 s with bounds and 5.749 s without them (13.0× for this step only). The [timing ledger](mount-replay.json) shows substantial variation. Agreement with a complete search does not remove recognition errors.

### Equal distance and the cost of new signs

For a square orthogonal sign table of side $n$, encode the row and column of an address by two rows of the table. Their outer product paired with its negative has $2n^2$ signs, zero sum and distance $n^2$ to every other expanded word. Each physical factor tolerates strictly fewer than $n/4$ flipped bits when decoded separately. The two packed factors take $2n$ bits. Distances on the packed wire differ according to how many factors changed. The [eight product results](../../../research/formal/StreamFactors.lean) use the row identity from [the Walsh proof](../../../research/formal/StreamCode.lean). [Kernel audit](../theory/factors.json).

Maximal runs of exactly recognizable characters use ordinary content tokenization. Color, alpha, dimensions and the complete ink pattern matter. The remaining marks use a disjoint address range. In the native mixed alphabet $n=256$, so each transmitted address costs 64 bytes plus any new picture. This is an inspectable, redundant representation. It does not reduce the size of a trained network, imply uniform word probabilities, or permit recovery of a missing shape from a number on another page.
