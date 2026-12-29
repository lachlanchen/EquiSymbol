# Counting the letters before deciding where to cut

On 96 additional Chinese articles, the reader answered both questions in both unfamiliar printings on **25 articles** with either of the two Flow cameras. Its original eye managed three and an earlier refit managed 16. We kept the original application settings. The threshold for offering this camera was 32.

[Study design](protocol.md) · [Line model](method.md) · [Proof and limits](guarantee.md) · [Implementation](../../../equisymbol/glyph_measure.py) · [Scores and intervals](result.json) · [Recount](check.json)

## What changed

An isolated high point in a picture need not correspond to a separate letter. Two points may describe one shape, or one strong point may follow several weak ones. We assigned nonnegative mass to sites along a line. Its rounded sum determines the number of letters. In reading order, unit intervals of mass then specify how much of each local visual representation belongs in each letter. Their average gives the reader one query, one effective centre and one width per slot. A cut returns the corresponding **original pixels**. No transcribed passage was supplied.

The two runs per condition used the same 1,143,254 printed 24-mark windows of DuReader training text and the same additional optical exercises. Each fit took 24,576 updates, or 37,748,736 mark presentations. We updated 529,005 of the reader's 85,836,590 parameters. Point made separate site decisions. Density used the new fractional targets and ordered integration. Flow added a loss on deviations of the running count over a whole line prefix and over eight sites. The six update loops took 1,423.2 seconds in total on one RTX 4090 D. The enclosing training measurements recorded 339.9 kJ for the whole board, including work outside the updates. These measurements exclude the expense of earlier pretraining.

## Complete answers across printings

Each column below counts articles out of 96. The first collection repeats the earlier CMRC 2018 development material. The second takes the next eligible articles in that same collection. Other studies have used this corpus. Neither is an untouched publisher test.

| Eye | Repeated, all four | Additional, all four | Additional, serif pair | Additional, JPEG pair | Additional, other typeface pair |
|---|---:|---:|---:|---:|---:|
| Original | 15 | 3 | 11 | 9 | 11 |
| Earlier Focus | 24 | 16 | 18 | 22 | 26 |
| Point | 37, 34 | 20, 21 | 22, 23 | 26, 26 | 28, 32 |
| Density | 36, 38 | 22, 23 | 25, 24 | 27, 27 | 42, 42 |
| Flow | 40, 42 | 25, 25 | 27, 27 | 26, 26 | 47, 46 |

The four required answers are the two locations on a proportional serif page and the same two on its reduced JPEG. The last column is separate. It uses AR PL UMing CN with a Noto fallback and changes the line spacing, justification, column width and paper tone. We retained ordinary grid processing for regular inputs. Every eye returned 51 and 52 correct pairs on the two grids.

On the additional collection, averaging the two Flow runs within each article gave a gain of 22.92 percentage points against the original (95% paired bootstrap interval 14.06 to 31.77) and 9.38 against Focus (2.60 to 16.15). Against Point the gain was 4.69 (−0.52 to 9.90) and against Density 2.60 (−2.08 to 7.81). We drew 10,000 samples of whole articles without multiplicity correction. These results support improved optical training. They leave open how much credit belongs to ordered integration or the running-count penalty.

On the additional JPEGs, the first Flow run located all necessary marks for both questions on 55 articles, down from 58 for Focus. It gave 26 correct pairs, up from 22. On the other typeface the comparable figures were 90 versus 89 reachable and 47 versus 26 correct. Locating the letters and using them to answer are distinct problems.

## Why the earlier camera has a different JPEG count

The [earlier run](../reading-refocus/) used its refitted eye for the question as well as the page. This run preserves the original eye for all grid inputs, including every question. The [archive comparison](prompt_replay.json) matched 1,152 original source and question identities. With the original camera all answer pixels matched. For the earlier Focus weights the proportional and JPEG passage boxes still matched, but the question boxes changed on one of 192 questions per setting. Two JPEG answers changed. On the repeated articles Focus now gives 34 JPEG pairs versus 33 previously. Both give 24 articles with four correct locations. The earlier result stands.

An independent pass checked the emitted tapes, drawings, source positions, scores and interval comparisons for 12,288 calls. Its [recount](check.json) covers 134,360 marks in the answers. The [archive comparison program](../../../research/glyph_measure/prompt_replay.py) needs the private response ledgers.
