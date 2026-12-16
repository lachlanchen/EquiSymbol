# Write and resume a stream away from the training project

The 0.8.0 package loads seven trained writers. On a separate installation each produced the original marks, boundaries, source references and stop decisions on all 29 checks. The three input forms of the first OPUS question gave identical pictures. The three forms were text, token IDs and an anonymous ink sheet. A separate pictured prompt used a dictionary heading and a mark with no assigned name. Shared also continued from a prior reply after a change to one of its pictures.

[Validation plan](validation.md) · [Original four writers](base.json) · [Three forecast fits](future.json) · [Checks in the installed interpreter](../../../../../../../../../../../research/probe_ink_wheel.py)

## Running one writer

Install the wheel with its dependencies, including PyTorch from the `learn` extra for writing. The version can be built offline from [this source revision](https://github.com/lachlanchen/EquiSymbol/tree/1836dc03d93ffd62f81b0d979c7a1ebb14dd58c5) using `python -m pip wheel --no-index --no-deps --no-build-isolation .`. In a directory with the trained Shared weights, try

```bash
python -m equisymbol.writer --weights writer.safetensors \
  --sha256 ed99201b0c30a76536f7b10c378ff2d981467f48b66d77a95b66b6f35e0702e6 \
  --question $'Translate into English.\n春天来了。' \
  --output spring
```

Open `spring/index.html` to inspect the actual shapes and the optional readings. Use a new output directory on every call. Replace `--question` with `--question-image page.png` to use the camera, `--question-mark symbol.png` to preserve a single picture, or `--question-ink spring/question.html` to reuse the picture stream. Add `--history spring --through 1` to keep the first decision as feedback. To alter an existing mark, add `--edit-mark 0=shape.png`. The decision count and the cell index can differ because one decision can quote several marks. `--pictures-only` suppresses the output reading.

The wheel contains the camera and picture bank. Checkpoint files are separate. Address and Repeat require the 10,899,540-byte `projection.safetensors` via `--projection`. The other five can omit it for exact spelling of unambiguous marks. All five passed the additional check with that file removed. Training teachers and forecast predictors are absent from inference.

## What the timing covers

| Writer | SHA-256 prefix | Writer parameters | Checkpoint bytes | Load (s) | Typed (s) | Fresh CLI (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Address | `3f138e835b` | 54,752,710 | 219,027,408 | 0.608 | 0.809 | 2.835 |
| Repeat | `ee4679a475` | 54,752,710 | 219,027,408 | 0.633 | 0.795 | — |
| Dense | `e01c5e6cce` | 64,148,422 | 256,609,984 | 0.669 | 0.990 | 2.883 |
| Shared | `ed99201b0c` | 54,683,238 | 218,749,600 | 0.538 | 0.667 | 2.667 |
| Detached | `889bdd9dd8` | 54,683,238 | 218,749,600 | 0.585 | 0.707 | — |
| Displaced | `2c2598590b` | 54,683,238 | 218,749,600 | 0.543 | 0.708 | — |
| Ahead | `acff1b0a0d` | 54,683,238 | 218,749,600 | 0.563 | 0.662 | — |

Times are single observations on one CPU core with the projection available. Load is the measured restore in the installed process. Typed covers 64 decisions with the writer loaded. The separate fresh process starts from the same anonymous question and produces the full result directory. Those three previews also passed browser checks. The 64-decision limit measures portability and does not establish a correct translation or a natural stop.

Both checks built the wheel twice. All four copies had SHA-256 `5f7787c95f395832b87b251bb4ea69e39ee4d3182a19a3c6327e683abdaa7b31`. The archive holds 272 files in 28,421,235 bytes. Their contents total 41,900,362 bytes or 41,901,200 with the three installer records, before optional dependencies and weights. We installed without dependency downloads and ran isolated interpreters using the existing libraries. The two checks took 145.5 and 114.8 seconds and reached 2,522,632,192 and 2,204,676,096 bytes of peak group memory, with zero swap. The reports identify the original training receipts and model digests. Source passages and replies from the evaluation remain private.
