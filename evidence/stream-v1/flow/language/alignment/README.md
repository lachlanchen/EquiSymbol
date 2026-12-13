# A white page tests what the model saw

We changed one input at a time on the same damaged impressions in the [two-input comparison](../). Empty visual positions would remove the image channel and change the prompt length. Instead we supplied white images of the same size, and separately substituted a different article photograph with the same visual position count. In both cases the original reading and question remained fixed. In a third condition the page remained and the reading came from another article. This last change can affect the number of text positions.

### Exact answers with a natural stop

Each entry gives the number of exact answers, followed by the number of articles where both answers were correct. The final columns compare the intact request with the indicated change, in percentage points. Intervals use 10,000 paired whole-article resamples. The 344 questions had been evaluated previously.

| Photograph and text | English / 192 (96) | Chinese / 152 (76) | English difference, 95% interval | Chinese difference, 95% interval |
|---|---:|---:|---:|---:|
| Original + learned reading | 109 (31) | 47 (11) | — | — |
| White + learned reading | 115 (37) | 45 (9) | −3.12 [−7.29, 1.04] | 1.32 [−3.29, 5.92] |
| Other photograph + learned reading | 104 (29) | 42 (9) | 2.60 [−1.56, 6.77] | 3.29 [−1.32, 7.89] |
| Original + other reading | 72 (17) | 15 (2) | 19.27 [11.98, 26.04] | 21.05 [13.82, 28.95] |
| Original + unjoined lines | 81 (17) | 39 (9) | 14.58 [9.90, 19.27] | 5.26 [1.97, 9.21] |
| Original + source text | 109 (31) | 49 (12) | 0 [0, 0] | −1.32 [−3.29, 0] |

Correct readings mattered when the photograph was fixed. The advantage of the original photograph over a blank had an interval containing zero in both languages. The [criterion](design.md) for a gain from both sources therefore fails. White paper still invokes the visual network, so it cannot be treated as equivalent to omitting the visual branch. A changed reading also introduces potentially conflicting information. These observations do not identify the internal mechanism.

A separate result concerns the learned spacing and joining of broken lines. With the photograph present, it improved exact answers in both languages compared with the camera's raw lines. Replacing the complete reading with the publisher's text left little room for a further gain on this panel. This leaves the question of locating and formulating an answer after reading the page.

The single-GPU follow-up emitted 23,219 actions in 1,720 requests, one per question and intervention. All ten first requests repeated with identical images, address feedback, text and stopping. The run took 647.9 s on one RTX 4090 D, with 4.40 GB peak device allocation and 0.02463 kWh on the whole-board counter. The [independent check](verification.json) recounted all 96 intervals. The interface keeps the choice of input explicit.

[Source preparation](inputs.json) · [Execution](freeze.json) · [Detailed outcomes](result.json)
