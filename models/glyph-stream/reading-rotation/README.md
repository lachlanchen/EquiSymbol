# Two rotations for a visual reader

These files change the internal directions used by [the same 8B reader](../../../evidence/stream-v1/reading-edition/usage.md). Each update contains 81,920 learned real coordinates, uses ten blocks and needs the original Qwen3-VL-8B-Instruct model. The weights implement two different constraints.

| Update | Stored bytes | Expanded coefficients in use | Restriction |
| --- | ---: | ---: | --- |
| [Plane](plane.safetensors) | 327,768 | 163,840 | Move along two directions shared by all 4,096 channels in a block |
| [Tile](tile.safetensors) | 327,768 | 655,360 | Four stages of paired rotations inside each group of 16 channels |

## Reading a question

After the [local installation](../../../evidence/stream-v1/reading-edition/usage.md), start `python -m equisymbol.ilm_reader --serve`. Select the writer under the settings for **Ask**. You can continue a conversation using the same writer. The examples below use a fresh model process and a new output directory for each request.

```bash
python -m equisymbol.ilm_reader --arm plane --ask 'What is the difference between a letter and a sound?' --out from-plane
python -m equisymbol.ilm_reader --arm tile --ask 'What is the difference between a letter and a sound?' --out from-tile
```

The reader prints the question by default and reads the chosen strokes before taking another step. Save the visible answer, the EQG file and the trace. Compare the replies directly. For a paired test on a photograph, use the same `--page photo.jpg` argument with each writer. A wrong word may still look clear.

## Training and limits

Both updates received the same 32,768 requests in order, 2,048 steps of 16 and 589,192 supervised writing positions. At two sites per block, one map sees the existing normalisation output and returns a rotated vector. The two sites in a block share parameters. The rest of the backbone stays frozen. The objective includes the effect of the corresponding typed history and loss on the written answer. See the [exact updates](../../../equisymbol/visual_dialogue/reading_rotation.py), [course and decision rule](../../../evidence/stream-v1/reading-rotation/protocol.md) and [training receipt](../../../evidence/stream-v1/reading-rotation/).

Plane and Ink each gave both answers on 100 of 256 passages and 45 of 64 book entries. Plane gained ten complete passage pairs relative to Ink and lost ten others. Plane scored 77.11% on printed TextVQA questions, 0.41 percentage points behind Ink. Tile scored 77.02% and completed 94 pairs and 37 entries. Neither rotation met the requirements on typed questions and two-way translation. The default for locating evidence remains Ink. Ordinary conversation opens with the original writer. The [full comparison](../../../evidence/stream-v1/reading-rotation/) includes all controls, uncertainty and measured GPU costs.

In real arithmetic, rotation preserves local distances. The order of many projections changes. Rounding the resulting activation to bfloat16 also perturbs the local distances. None of these local conditions guarantees a correct answer. The frozen model still has 8,767,123,696 parameters. Computation includes its image encoder, the full language stack and output layer. The parameter reduction is restricted to the learned update relative to Ink. Neither fitting time nor total inference cost scales in proportion to the number of these coefficients.

## Identity

* Plane SHA-256 `bb9a772a7a93537b6750e03d3e166dc253c9f9adfe26630877e47f40c60fb6c9`
* Tile SHA-256 `b09e1a6f98b0fa4b97755530456c1869cc554e98be36925abf04fb68354d512b`

The reader checks the weights and the original model when applying an update. Use these as research candidates on their intended backbone. Consult the [backbone card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and the source terms for the [teaching data](../../../evidence/stream-v1/ink-prediction/).
