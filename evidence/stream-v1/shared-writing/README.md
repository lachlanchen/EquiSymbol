# Three ways of reading with one writing program

[Run the reader](../visual-values/usage.md) · [Why caching is possible](theory.md) · [Fixed test](protocol.md) · [Complete traces](replies.jsonl.gz) · [Raw times](time.jsonl.gz) · [Independent count](result.json)

In the installed reader add `--compiled` to the server command.

```sh
python -m equisymbol.ilm_memory --serve --compiled --port 8198
```

Open [the desk on the same computer](http://127.0.0.1:8198/) after startup. Choose Original, Level or Detail. The three readers can keep different memories of a picture. After the first mark they use the same operations to write the rest of the answer. Each step still has to read the ink back. The server loads the 8B backbone once. Other readers and incompatible requests use their ordinary execution paths. The [two-tab browser check](server.json) matched all nine reference packets and images, including two follow-up answers and a return to the original question after another reader ran.

## How long does a mixed panel take?

Wall time in seconds. Each row uses the median of four full passes through that group, with ordinary and shared execution alternating their starting order. Photo and question preparation, drawing, readback and packaging count. Each question runs independently except for an explicit continuation about the second train. We counted every answer including the eleven out of 36 that reached the limit.

| Same requests grouped by | Requests | Ordinary | Shared | Paired passes faster |
|---|---:|---:|---:|---:|
| Original | 12 | 16.295 | 14.640 | 4/4 |
| Level | 12 | 12.607 | 11.449 | 4/4 |
| Detail | 12 | 14.688 | 13.283 | 4/4 |
| 1–8 decisions | 10 | 5.270 | 5.324 | 1/4 |
| 9–32 decisions | 14 | 16.240 | 15.181 | 4/4 |
| 33–128 decisions | 12 | 22.224 | 18.881 | 4/4 |
| **All** | **36** | **43.794** | **39.406** | **4/4** |

The same 36 responses took 10.0% less time. The shortest group showed no consistent benefit. Total GPU board energy over a median pass fell from 10.70 to 10.22 kJ. This includes all uses of the board during measurement. It omits the host. The comparison used one RTX 4090 D, one CPU core, no swap, PyTorch 2.11.0 and Transformers 4.57.6. The loader took 32.87 s in the measurement run. Setup for the 52 recorded lengths added 3.92 s and 974 MiB in retained allocation. At this mix of lengths the extra time was recovered after about 0.89 panels. Peak allocation across all checks was 18.83 GiB. Concurrent service and other devices remain unmeasured.

## What has to agree?

The [attention check](attention.json) first compared 160 lengths. The full test covered 36 requests under three readers and three interventions that changed the first mark. The audit examined 192,350,976 scores at 1,266 positions. All scores, image packets, decisions, stops and 28 retained states matched, including follow-ups after another request. The 36 ordinary requests alone took 1,259 decisions. Every timed output also agreed with its recorded answer in all 288 runs. This is a result about execution. The same errors and unfinished answers remain.

[Kernel](../../../equisymbol/visual_dialogue/shared_writing.py) · [Browser integration](../../../equisymbol/compiled_ink.py) · [Audit](../../../research/shared_writing/measure.py) · [Result](measured.json) · [Lean statements](../../../research/formal/SharedWriting.lean)
