# A single visual model outside the training checkout

[Reader](../../../equisymbol/visual_system.py) · [Command line](../../../equisymbol/single.py) · [Assembly](reading.json) · [Offline check](portable-reading.json) · [Evaluation plan](protocol.md) · [Interface plan](portable.md)

The camera turns a page into a sequence of crops and keeps their coordinates. The reader works on a second sequence, where a matching glyph can replace a crop. Both sequences travel with the page. A reply can return the source ink, carry an unencoded picture back into the model or give a suggested spelling. The same visual field supplies the reading, completion and writing paths.

## What comes out

What did the camera see when asked “Who wore a coat?” Only this PNG and the question were supplied.

![An original uncut line about a baker](examples/print.png)

| Camera crops | Working glyphs |
| --- | --- |
| ![The original ink in reading order](examples/page-original-1.png) | ![The working sequence for the same line](examples/page-working-1.png) |

The selected reply was “The baker”. Its [original evidence](examples/picture-evidence.png) retains the source shapes. The working reply is shown below.

![Generated answer glyphs spelling The baker](examples/picture-answer.png)

The exact mapping from known working pictures returned the correct string here. The separate learned projection guessed several wrong letters. The two readings have different meanings. A printed answer may survive intact even when that projection fails. For an input without a code, the camera can retain the picture. Here the first mark in a mixed stream has its original colour.

![A blue unencoded shape followed by Chinese text](examples/mixed-original-1.png)

The same reader made a substantive error on “树在哪里？” given “院子里有两棵树，水池旁边是草地。” It pointed to the grass beside the pool. The trees are in the courtyard.

![The returned Chinese answer wrongly describes the grass](examples/zh-read-answer.png)

Free writing is less reliable still. Asked who has a red coat, with the baker and a sailor mentioned in the source, the pen repeated the opening name and continued into an unrelated phrase until the 48-decision limit. Given the earlier Chinese question it stopped naturally after “草地。” Both complete outputs are shown.

![The English writer continues into an unrelated phrase and stops at the cap](examples/en-write-answer.png)

![The Chinese writer replies with the word for grassland](examples/zh-write-answer.png)

These are fixed transport examples. [Paired document scores](../reading-transfer/) and [free writing measurements](../page-encoder/writing/glyph-law/student/) address accuracy on larger samples. All twelve [image digests](examples/images.json) are available.

## Running a local copy

The offline check uses an assembled model on the training machine. This source release includes code and measured outputs. It does not distribute the private checkpoints or the training collections. With an authenticated model directory install the [stream](../../../requirements-stream.txt) and [ink](../../../requirements-ink.txt) dependencies, then build a self-contained project folder. Use a Linux x86-64 environment with a C++17 compiler, AVX2 and FMA. The checked runtime used Python 3.10 and PyTorch 2.11.0. Software dependencies remain external.

```sh
python -m research.one_model.directory "$MODEL" "$MODEL_SHA256" ./application
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B ./application read --question "Who wore a coat?" \
  --source-image evidence/stream-v1/one-model/examples/print.png --output ./quote
python -B ./application stream --source-ink ./quote/answer.html \
  --pictures-only --output ./again
python -B ./application stream --source-mark evidence/stream-v1/one-model/examples/mark.png \
  --source '红色的大衣在哪里？' --output ./mixed
```

Each call needs a new output folder. A stream keeps the original and working sheets separately. Use `--source`, `--source-tokens` with a JSON array of native IDs, `--source-ink` with a saved sheet, `--source-mark` for one unencoded picture or `--source-image` for a complete page. The question takes the same forms. Append options in reading order. Use `complete` with zero-based `--hide` positions to reconstruct covered marks. Use `write` for an unconstrained continuation, and inspect `stop` in the returned record.

## Scope and cost

One 20,732,233-parameter system used Local, Shared and Guided with a fixed optical table. The assembly retained the selected reader and camera, the shared drawing path and a single pen. Its 224 responses matched those of the constituent models, including 64 each on separated marks, clean pages and JPEG pages and 16 each for restoration and writing. This is a consistency test.

The first isolated builds exposed missing runtime files for the stamp inventory and the reverse mapping. The corrected application lists these resources explicitly and verifies the assets opened by both restores. It reproduced all 21 API checks in an isolated Python process. Four fresh command-line processes reproduced saved outputs and metadata in 3.57–4.26 seconds each on one CPU core. The isolated API process peaked at 1,026,020 KiB. The 249 inventoried project files and their manifest total 116,452,885 bytes, including 14,609,440 bytes for optical reuse. The package includes no separate question-answering service or teacher. No spelling decision is fed back into free writing.
