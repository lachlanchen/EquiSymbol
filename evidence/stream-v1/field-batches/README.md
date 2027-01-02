# A list of requests through one local application

[Run the jobs](../../../docs/linked-pages.md) · [Plan](protocol.md) · [Complete results](run.json) · [Source](../../../research/field_batches/launch.py)

The installed command returned a complete reading on all 24 requests in one process. The camera and CPU reader opened on the first request. The fifth request loaded the larger writer. The remaining questions used that same resident body, even when switching to arithmetic or translation.

## Jobs in order

Run the [first seventeen requests](../studio-batch.jsonl) with `ilm-glyph-studio --batch evidence/stream-v1/studio-batch.jsonl --out notice-results` from the repository root. They include source pictures, typed words, glyphs and the reader's native indices. The application check added the remaining eligible [examples](../field-studio/trial.json) and an earlier question. These examples check transport and the change of task. They do not measure accuracy on new questions.

| Line | Action | Text | End | 4B available | Opening s | Call s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | quick | 30 July | shown | CPU | 1.164 | 1.402 |
| 2 | read | 30 July | shown | CPU | 0.000 | 0.053 |
| 3 | read | The riverside pool opens on 18 June. The indoor pool will reopen on 30 July. | shown | CPU | 0.000 | 0.342 |
| 4 | read | When will the indoor pool reopen? | shown | CPU | 0.000 | 0.123 |
| 5 | answer | 30 July | eos | Loaded | 36.684 | 37.171 |
| 6 | read | 30 July | shown | Loaded | 0.000 | 0.002 |
| 7 | answer | 30 July | eos | Loaded | 0.000 | 0.634 |
| 8 | answer | 30 July | eos | Loaded | 0.000 | 0.132 |
| 9 | answer | 30 July | eos | Loaded | 0.000 | 0.121 |
| 10 | answer | 30 July | eos | Loaded | 0.000 | 0.086 |
| 11 | answer | 八点 | eos | Loaded | 0.000 | 0.342 |
| 12 | read | 八点 | shown | Loaded | 0.000 | 0.001 |
| 13 | work | 14*8=112; 112-37=75 &#124; 75 | eos | Loaded | 0.000 | 0.460 |
| 14 | work | 18*12=216; 216-59=157 &#124; 157 | eos | Loaded | 0.000 | 0.418 |
| 15 | answer | 八点 | eos | Loaded | 0.000 | 0.086 |
| 16 | read | 八点 | shown | Loaded | 0.000 | 0.002 |
| 17 | quick | 30 July | shown | Loaded | 0.000 | 0.241 |
| 18 | recall | Jupiter | eos | Loaded | 0.000 | 0.100 |
| 19 | recall | 木星 | eos | Loaded | 0.000 | 0.078 |
| 20 | recall | 木星 | eos | Loaded | 0.000 | 0.077 |
| 21 | paths | 14*8=112; 112-37=75 &#124; 75 | eos | Loaded | 0.000 | 0.659 |
| 22 | paths | 18*12=216; 216-59=157 &#124; 157 | eos | Loaded | 0.000 | 0.651 |
| 23 | translate | 读书会每周二在格林街图书馆举行。 同组人周五在城市博物馆举行短途参观。 | shown | Loaded | 0.000 | 0.533 |
| 24 | answer | 30 July | eos | Loaded | 0.000 | 0.106 |

Call time includes opening and inference. The complete 24-line process including command startup, disk writes and exit took 46.69 s. The on-disk check reopened 62 paired files. In six places a later request reused an earlier stream without retyping. The first command received a malformed third line via standard input. It rejected that line, completed line four with the earlier reply and exited with status 2 in 3.89 s. The controller in the receipt is separate from the foreground application.

## Paired requests

| Lines | Page | Question | Answer glyphs | Text | End |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-17 | Same | Same | Same | Same | Same |
| 5-7 | Same | Same | Same | Same | Same |
| 8-9 | Same | Same | Same | Same | Same |
| 9-10 | Same | Same | Same | Same | Same |
| 9-24 | Same | Same | Same | Same | Same |

Lines 5 and 7 compare the earlier readings with direct image intake. Lines 8 through 10 compare native indices, text and saved streams. The remaining pairs repeat questions across task changes. The trace records a support flag for the quick CPU quotation. These checks use no answer labels to correct a result.

The same page and question reached the writer from text, paired streams or model-specific IDs. All five measured pairs returned identical glyphs. The date in the test picture and the Chinese bus time were read correctly. These are fixed examples. The [source intervention](../reusing-ink/) checks what happens when the content of the reading changes.
