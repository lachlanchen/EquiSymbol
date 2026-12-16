# A smaller drawing rule lost arithmetic answers

The compact [Shared pen](../design.md) improved [translation overlap](../translation.md) over an equal continuation with the original pen. Would a reader want it for everything? In the [prespecified comparison](../evaluation.md) it passed **12 of 14** checks. Both failures were arithmetic. The original writer remains the default.

We generated each reply before grading and closed all four histories [together](freeze.json). For each model the 15,280 requests comprised 6,976 examination inputs, 2,048 separate question and passage inputs, 3,072 supplied illustrations, 1,024 autonomous lookups and 2,160 unfamiliar-picture trials. These are reused diagnostic sets. The first 14 rows below carry the replacement decision. Other results include the separate question view and all assignments in the [score ledger](result.json).

## Correct responses

Address is the original writer. Each continuation saw the same 634,132,504 additional supervised actions with the old pen (Repeat), a row per drawing (Dense), or shared rows (Shared). We kept a continuation eligible only if each accuracy stayed within two percentage points of Address or improved. This check compares counts before rounding. It is not an equivalence test. The last column reports Shared minus Address in percentage points, with paired 95% intervals from 10,000 draws over the original evaluation units. Questions about the same entry travel together. These intervals describe one fit per condition.

| Task | Cases | Address | Repeat | Dense | Shared | Difference [interval] |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic EN | 640 | 283 | 229 | 271 | 251 | -5.00 [-8.13, -1.88] |
| Arithmetic ZH | 640 | 61 | 34 | 46 | 45 | -2.50 [-4.38, -0.78] |
| MGSM EN | 250 | 6 | 7 | 5 | 8 | +0.80 [-0.80, +2.40] |
| MGSM ZH | 250 | 1 | 0 | 1 | 1 | 0.00 [0.00, 0.00] |
| XQuAD EN | 1190 | 744 | 738 | 759 | 756 | +1.01 [-0.95, +2.87] |
| XQuAD ZH | 1190 | 335 | 341 | 350 | 346 | +0.92 [-1.45, +3.30] |
| MLQA EN | 512 | 305 | 306 | 305 | 311 | +1.17 [-1.56, +3.91] |
| MLQA ZH | 512 | 81 | 89 | 91 | 91 | +1.95 [-0.20, +4.30] |
| Book entry | 1024 | 573 | 574 | 573 | 567 | -0.59 [-1.56, +0.39] |
| Reversed forms | 1024 | 569 | 567 | 563 | 562 | -0.68 [-1.76, +0.29] |
| Substituted forms | 1024 | 575 | 578 | 571 | 572 | -0.29 [-1.17, +0.59] |
| Self-requested entry | 1024 | 2 | 2 | 7 | 3 | +0.10 [0.00, +0.29] |
| Unknown marks EN | 464 | 294 | 308 | 297 | 304 | +2.16 [-1.08, +5.60] |
| Unknown marks ZH | 256 | 19 | 24 | 21 | 24 | +1.95 [-0.39, +5.08] |
| MLQA EN, exchanged | 512 | 2 | 3 | 1 | 1 | -0.20 [-0.59, 0.00] |
| MLQA ZH, exchanged | 512 | 1 | 1 | 1 | 0 | -0.20 [-0.59, 0.00] |
| Unknown marks EN, blank | 464 | 55 | 76 | 89 | 82 | +5.82 [+3.02, +8.63] |
| Unknown marks ZH, blank | 256 | 1 | 0 | 0 | 0 | -0.39 [-1.17, 0.00] |

Both arithmetic deficits have intervals below zero. For the 640 English questions every Shared answer ended normally. Compared with Address it gained 36 answers and lost 68. Giving those replies more time to end cannot fix the errors. Repeat failed both arithmetic checks and Dense failed the Chinese one. The failures are not unique to sharing rows.

On XQuAD and intact MLQA all four Shared counts rose, but every paired interval includes zero. With the passages exchanged, only one of the 1,024 Shared replies matched the requested answer. The exchanged condition tests whether answers depend on the passage.

An illustrated entry earns credit for the correct name, reading, both requested pictures in order and a natural end. With an intact entry Shared returned the pictures in order 937 times and satisfied the combined criterion 567 times. Given only the request, it retrieved the entry on **3 of 1,024** occasions. These trials use the writer’s own request to a training shelf. A separate search model or a supplied entry changes the task.

In the unfamiliar-picture test each intact question was asked under two different assignments. The counts pool individual assignments. They do not require the two questions on a page to succeed under both assignments. Shared returned the requested image somewhere in 112 of 256 Chinese replies, but only 24 met the exact criterion. Blank removes the question cue. The report retains the [source definitions](../../transfer/protocol.md).

## Physical outputs and cost

| Writer | Cells | Lifted | Drawn | Unnamed | Wall s | GPU GiB | Board kJ | Readback s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Address](address.json) | 967939 | 792384 | 175555 | 7109 | 259.70 | 0.61 | 29.536 | 192.83 |
| [Repeat](repeat.json) | 954964 | 772890 | 182074 | 7086 | 267.09 | 0.61 | 30.390 | 195.57 |
| [Dense](dense.json) | 943311 | 771525 | 171786 | 7111 | 255.86 | 0.64 | 29.567 | 192.58 |
| [Shared](shared.json) | 955234 | 778466 | 176768 | 7091 | 259.95 | 0.61 | 29.500 | 190.44 |

One RTX 4090 D ran each complete condition, including serialization. Wall time and the whole-board energy interval exclude the subsequent CPU readback. GPU memory is peak allocated. Readback records count the cells returned by source intervals and newly drawn cells separately. An unnamed image is a visible result, not a claim that the writer identified its meaning. The counts include control conditions and unsuccessful answers.

The [readback](../../../../../../research/glyph_law/retention.py) reconstructs the issued source lookups and keeps private answer ledgers by digest. The [comparison](../../../../../../research/glyph_law/retained.py) verifies identical question addresses and grading units before taking paired differences. Each [Address](address-reading.json), [Repeat](repeat-reading.json), [Dense](dense-reading.json) and [Shared](shared-reading.json) record binds the same four-way release.
