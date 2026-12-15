# Reusing address weights on a CPU

Reusing an internal layer removed 317,440 bytes from an illustrated writer's deployment. The compact method changed some pictures and took about the same time as the full correction. The [source comparison](../result.json) kept the full method.

## One draft, six readings

The [replay](result.json) used the same 64 questions as the [previous CPU measurement](../../inference/). For each question the visual pointer chose a title, the local dictionary opened a page and the writer made one draft. All six heads processed the same draft. At 712 drawing decisions the gate kept 74 original images and requested 638 lifts from an input. The table compares those lifts with the full correction. The two kinds of disagreement matter because the source of a shape can change even when the visible answer stays the same.

| Head | Same position | Different address but identical ink | Different ink |
| --- | ---: | ---: | ---: |
| Full | 638 | 0 | 0 |
| Rank four | 284 | 0 | 354 |
| Shared | 72 | 330 | 236 |
| Replacement | 444 | 0 | 194 |
| Correction | 526 | 20 | 92 |
| Distilled | 613 | 11 | 14 |

Storage-address checks confirmed reuse for the shared, correction and distilled heads. All seven CPU paths, including the draft, reproduced the current GPU actions, images and stops on this sample. In a separate historical check on 1,024 requests the new GPU run changed one draft image, two rank-four outputs and no full outputs. None of the old grades changed.

## Complete cost

Each row includes a full lookup and response on one CPU core. Warm passes read all 64 questions in the same order, alternating the order of methods. The cold measurements start a fresh process for each of the first English and Chinese requests. The packaged data include dictionary access and writing assets. The source footprint adds 656,533 bytes per configuration before installed dependencies.

| Head | Three warm passes, seconds | Median | Two fresh calls, seconds | Fresh peak, KiB | Data, bytes |
| --- | --- | ---: | --- | ---: | ---: |
| Full | 64.41, 65.32, 64.96 | 64.96 | 2.91, 2.95 | 960,456 | 566,249,865 |
| Distilled | 66.66, 64.09, 65.30 | 65.30 | 3.13, 2.83 | 960,392 | 565,932,425 |

The [complete check](protocol.md) took 478.7 seconds including repeat calls and provenance verification, with 1.20 GiB peak group memory and no swap. The compact address update is a small part of the system. Its size cannot establish a reduction in end-to-end inference time or in the writer's main parameter count.
