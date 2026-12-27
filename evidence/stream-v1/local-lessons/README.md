# A reader can learn a local correction and resume from disk

[Teach a reader](../../../docs/teach-pages.md) · [Test design](protocol.md) · [Training and table splits](data.json) · [Movement of a learned map](theory.md) · [Lean](proof.json) · [Whole answers](result.json) · [Independent counts](recount.json)

On 192 held-out tables the continued reader answered 252 of 384 questions, compared with 250 before the course and 257 for the original pretrained reader. **The course did not establish an improvement.** The same continued reader, shown the next table instead, fell to 18 correct answers.

## Questions about two different values

Each table had two questions with different answers. One point requires a complete, naturally stopped glyph stream and exact equality to the single answer after normalising Unicode, case and space. All 1,536 replies ended naturally. The columns under In a cell and Other split correct answers according to whether the reference occurred inside one cell. Both counts tables.

| Reader | Right /384 | Both /192 | In a cell /244 | Other /140 |
| --- | ---: | ---: | ---: | ---: |
| Original | 257 | 92 | 185 | 72 |
| Plane | 250 | 87 | 179 | 71 |
| Continued | 252 | 87 | 179 | 73 |
| Continued on another table | 18 | 0 | 11 | 7 |

Against Plane the continued reader gained seven questions and lost five. The change was +0.52 percentage points (95% interval −1.30 to +2.34). Against Original it gained 14 and lost 19 (−1.30 points, −4.17 to +1.56). The difference from reading another table was +60.94 points (+55.47 to +66.15). We resampled whole tables in 10,000 paired draws. The [original glyph check](sealed.json) verified the source pixels, all decisions including stops, the final display and the saved streams before any reference scoring.

We used the first table split of [WikiTableQuestions](https://github.com/ppasupat/WikiTableQuestions/tree/7d455a5a707b96341ef72aff9428749d443d8aa9) by [Pasupat and Liang](https://aclanthology.org/P15-1142/), CC BY-SA 4.0. We typeset complete tables that fit the page and retained eligible questions with a single reference. This is a filtered development comparison. We use exact string matches. The published benchmark scores denotations. Exposure of the pretrained model is unknown. The tables, lessons, learned weights and raw answers remain local.

## How the course ran

The course gave a Plane reader 2,048 lessons from 544 distinct tables in one pass, with eight questions per update. The model saw 2,597,797 positions and 8,129 supervised actions. The 81,920 trainable numbers fit in a 327,768-byte weights file. Serving also uses a 118,254-byte training record. Continuing training requires the additional 655,520-byte optimizer state. The shared system still uses 8,825,805,226 parameters before these updates, including 8,767,123,696 in Qwen3-VL-8B-Instruct.

- A [first process](first.json) stopped at update 128. A [separate check](audit.json) performed just update 129 from that point. The second training process restarted at 128 and wrote the [final state](terminal.json) at 256.
- After the final save, [the check in the training script](../../../research/local_lessons/train.py#L97) compared JSON lists against live Python tuples and [exited with an assertion](terminal.log). The saved model and optimizer digest for step 129 already matched. An [independent CPU pass](../../../research/local_lessons/finish.py) restored all three filesets, matched all 129 overlapping records and checked every update against the ordered lesson hashes. No update was rerun to resolve this error. For a new experiment compare the two records after the same JSON round trip.
- The two training processes ran for 1,196.1 and 1,383.7 seconds including loading and saving. The independent one-step check took 85.3 seconds. Peak allocation in the first process was 18.97 GiB. The last logged peak for the second was 19,424 MiB, rounded down. The first process used 186.84 kJ on the board, the check 6.72 kJ. Final energy and exact allocation for the second process were unavailable after the assertion. [Generation](writing.json) took 2,196.3 seconds inside the four-condition loop, 2,283.6 seconds overall, on one RTX 4090 D. Its board interval used 317.29 kJ.

The [browser session](browser.json) tested an unrelated public article, a follow-up, a reader change in each direction and a translation without a page. The first and repeated local readings returned exactly the same glyph stream. This is an interface test, separate from the table scores.
