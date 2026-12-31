# When a second reading helps

The compact writer answered 111 of 188 English screen questions exactly from the two photographs alone. Showing it the same photographs and a transcription from the visual reader raised that count to **127**. Sixteen answers improved and none regressed. The 8B writer gained three on balance. For this larger model the uncertainty includes no gain.

The [registered test](protocol.md) reuses the [earlier page study](../unread-print/). Each request contains a picture of the question and another of the passage. [Hands](../writing-hands/) reads them into two streams of marks, retaining the source rectangles and unrecognized shapes. It has 2,019,774 learned parameters. The language model sees proposed spellings and a square for each unrecognized shape. In the displaced condition only the proposed passage spelling comes from the control page. The original photographs and proposed question stay fixed. No person corrected a transcription.

## Complete answers

Each cell gives the number correct and the total request seconds for that row, with the camera charged to every condition that uses its draft. The existing compact baseline comes from the earlier run. Times exclude model restoration. A correct reply must finish and match one accepted answer after compatibility normalization, case folding and whitespace removal.

| Material | Qwen3-VL | Photos alone | Both | Displaced | Transcription only | Automatic |
|---|---|---:|---:|---:|---:|---:|
| English, 188 | 2B | 111 · 23.9 | 127 · 37.9 | 112 · 42.4 | 135 · 28.4 | 132 · 3.9 |
| English, 188 | 8B | 132 · 36.1 | 135 · 54.4 | 121 · 57.8 | 137 · 38.9 | 132 · 5.2 |
| Chinese, 44 | 2B | 7 · 8.1 | 15 · 6.8 | 11 · 8.9 | 11 · 6.2 | 7 · 8.0 |
| Chinese, 44 | 8B | 15 · 6.8 | 16 · 10.6 | 15 · 10.3 | 15 · 7.4 | 15 · 7.0 |

In English, giving both streams to the 2B model improved accuracy by 8.51 percentage points over photos alone (95% paired interval 4.79 to 12.77) and 7.98 over displaced text (3.72 to 12.77). Only this model and language cleared both thresholds. In Chinese the 2B difference against displaced text has a lower endpoint of zero. With the 8B model, the lower endpoints against photos alone were negative for both languages. Transcription alone had the highest English counts, but neither writer finished faster that way. No transcription-only condition met both the time and accuracy requirements. The intervals resample questions within collections over 10,000 draws. These screens were used before, so the choice of a new default requires a fresh test.

The automatic reader chose Lines for 187 English requests and the general writer for one. It sent all 44 Chinese requests and all 160 other document questions to the general writer. On the latter 160, the compact and larger writers scored 106 and 115. Across all 392 questions, automatic versus general scored 245 versus 224 for 2B and 262 versus 262 for 8B. The aggregate tie for the larger installation includes 26 gains and 26 losses.

## What the reader saw

All 464 photographs produced a stream. An exact transcription is a more stringent condition than getting the answer right. For Chinese in particular the spacing convention matters. Before normalization, only 10 of 44 whole passages matched. After normalization, 31 matched.

| Screen | Length in characters | Raw edits | Raw exact | Normalized edits / length | Normalized exact | Unnamed marks |
|---|---:|---:|---:|---:|---:|---:|
| English passage | 121,823 | 646 | 43 | 529 / 100,188 | 62 | 22 |
| English question | 7,929 | 15 | 174 | 1 / 6,655 | 187 | 1 |
| Chinese passage | 9,785 | 2,619 | 10 | 21 / 7,122 | 31 | 1 |
| Chinese question | 523 | 40 | 7 | 3 / 523 | 41 | 0 |

The [generation records](8b.json) include 1,480 new replies from the larger writer, with 17.85 GiB peak GPU allocation. [Compact generation](2b.json) added 696 at 4.39 GiB. The [joint check](closure.json) verified both sets before grading. A missing counter key in the first scoring run was treated as its actual zero count on retry. The source images, drafts, replies and scoring rule stayed fixed. The [recount](check.json) checks all 2,960 records including the earlier responses, and all 96 intervals. The [results](result.json) give separate collection scores. The [per-question ledger](scores.jsonl.gz) omits the source, transcription and reply text. Code for [the camera and writer](../../../equisymbol/draft_reader.py) and [the comparison](../../../research/visual_draft/) is public. Source photos, full packets and generated answers remain local.
