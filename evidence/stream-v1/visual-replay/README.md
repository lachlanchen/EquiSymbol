# Writing one reply at a time

[Design](protocol.md) · [Original single replies](../visual-dialogue/single.json) · [GPU checks](trial.json) · [Measurements](result.json) · [Browser comparison](browser.json) · [Implementation](../../../equisymbol/visual_dialogue/flow.py)

**The trained reader took 8.09 seconds to answer 52 requests, down from 10.67 seconds.** The same program applied to the longer replies of the frozen model reduced the time from 54.17 to 33.96 seconds. Both use the original model and its full score table. These are repeated warm measurements on an RTX 4090 D, with one CPU core, including opening each image from bytes, locating its marks and writing the complete output packet. The time a person takes to enter a question is outside the measurement.

| Reader | Decisions per pass | Ordinary / replay (s) | Speed ratio | Ordinary / replay board energy (kJ) |
|---|---:|---:|---:|---:|
| Frozen | 4,381 | 54.17 / 33.96 | 1.60 | 10.26 / 8.14 |
| Prediction update | 505 | 10.67 / 8.09 | 1.32 | 2.09 / 1.83 |

The two readers wrote very different answers. Each ratio compares implementations **within one row**. Four passes per implementation alternated order. The medians include 29,013 supplied positions per pass. Board readings include other activity on that card and exclude host consumption. The extra live allocation for the replay program was 9,593,856 bytes. Its 29 CUDA graphs took 0.290 and 0.058 seconds to construct, respectively, in the same process. Both remained resident during the compared passes for each reader. Maximum device allocation across the experiment was 4,787,309,056 bytes. [A first incomplete run](verification.md) exposed a missing length field on disk. Its costs and timings are separate.

## Which operations can be reused?

The input can change in size. During continuation, the keys and values grow with every answer mark, but the current query has a fixed shape. The program replays the fixed operations between calls to attention and gives attention the actual history, without padding. It also finds the winner and counts exact ties among permitted leaves on the GPU. Only two integers are needed for that decision, where the ordinary path transfers the full score vector. The selected piece still becomes marks. The next step uses the code recovered from those marks. An intervention on the feedback uses the ordinary implementation. Different tabs have separate histories. No answer text is cached.

In a separate score comparison all **742,359,296** scores agreed exactly. All 104 pairs matched their historical individual runs. All 832 timed replies had identical original and displayed marks, text, boundaries, ties, feedback and stopping decisions. A Chromium comparison then recovered all 12 ordinary replies and 11 replies through the reference interface, with the same 561 decisions and the same original and displayed EQG and PNG files. The source change and saved-layout checks passed. Equality here includes the earlier incorrect and incomplete answers. Neither property guarantees equality on an unseen problem or another machine.

## Open a reader

From an installation with the [model assets](../visual-input/room/) and a free card, run one of the following commands. The second also requires the local source books and index. On the same computer open [English](http://127.0.0.1:8193/) or [中文](http://127.0.0.1:8193/?lang=zh) while the server runs. Type a question directly or open an image or a saved stream. The page is optional.

```sh
python -m equisymbol.reading --device 0 --replay
python -m equisymbol.reading --device 0 --replay --books expanded
```

Leave out `--replay` for ordinary execution. The GPU reader shares a lock with training. The [Python interface](../../../equisymbol/reading.py) can also hand the output of one request to the next.

```python
from equisymbol.reading import open_reader

with open_reader(device="0", replay=True) as reader:
    question = reader.ingest("Translate into Chinese. The boat leaves tomorrow.")
    reply = reader.ask(question)
    record, files = reply.export(reader.model)
    print(record["text"], record["stop"])
    # Use the emitted marks as the next source.
    next_reply = reader.ask("When does the boat leave?", page=reply.glyphs)
    print(next_reply.result.answer.text, next_reply.result.answer.stop)
```

To supply an image instead, pass its bytes to `ingest`. The returned object retains the ordered regions, their coordinates and the rest of the paper. To require visual encoding of familiar question glyphs, pass `sight=True` to `ask`. The [check on ordinary questions](../visual-retention/) shows how much the choice of presentation can matter.
