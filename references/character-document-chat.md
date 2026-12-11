# Reading a character explanation in document chat

Upload the complete page below to document chat and ask how the dictionary explains the character. On the 遞 entry the model answered “「辵」表义，「虒」表音。图中收录：篆书。” In a fresh conversation with the explanation removed, its answer was “图中没有《说文》释文，无法据此确定构形。页上收录：篆书。” Both generations ended naturally. The page is a rendering of a dictionary entry with catalogue forms. The browser displays the model's decoded tokens and can also show its predicted ink. [Complete page](../evidence/character-chat-v2/desk/full-source.png) · [Page without the explanation](../evidence/character-chat-v2/desk/missing-source.png) · [Both recorded browser replies](../evidence/character-chat-v2/desk/replay.json)

[![The chat reads the semantic and phonetic components of the pictured entry](../evidence/character-chat-v2/desk/full.png)](../evidence/character-chat-v2/desk/full.png)

A shared Qwen3-VL-2B-Instruct decoder has two sets of learned weights for reading pictures. A classifier of 625 layout features and a classifier of the latest question select the historical adapter when both identify its task. The question classifier learned from 33 formation questions and 3,016 other requests. It activated on one of 754 ordinary calibration questions. Its 44,928 word and character features and the historical weights occupy an additional 7,062,382 bytes on disk. Neither headword records nor edition answers enter generation. Template-based formation answers were part of the historical adapter's supervision. Model outputs often follow that phrasing. [Training receipt](../evidence/character-chat-v2/fit.json) · [Model implementation](../radial/character_chat.py)

## Independent paired reading

Each of 32 further headword families had a complete and a stripped page. Traditional and simplified variants were grouped. Four evaluation questions were assigned cyclically, including an English question requesting Chinese output. A correct full response had to name both components in the right roles, name all the displayed script categories, and stop. A correct missing-page response had to acknowledge insufficient evidence, avoid asserting a decomposition, and stop. The pretrained model's exposure to the edition is unknown. The 32 heads were absent from the project's earlier formation training and reservations. [Source reservation](../evidence/character-chat-v2/source-reservation.json)

| Correct replies or pairs | Previous document chat | Released character-aware chat |
|---|---:|---:|
| Complete entry | 0/32 | 8/32 |
| Explanation removed | 0/32 | 27/32 |
| Correct on both views of the same head | 0/32 | 6/32 |

The paired increase was 18.75 percentage points, with a 95% family-bootstrap interval of 6.25 to 34.38 points. Twenty-two of the 27 credited missing-page replies explicitly named the unavailable evidence or analysis. Three stripped pages still elicited unsupported components. On 梧 the full-page reply identified 木 and 吾 but omitted the Warring States category. On 歁 it correctly identified 欠, 甚 and seal script and acknowledged the missing clause on the stripped page. The scores cover this edition, layout and group of phonetic compounds. They do not measure a full historical chronology. [Frozen replies and grades](../evidence/character-chat-v2/result.json) · [Edition and token recount](../evidence/character-chat-v2/audit.json)

An earlier selector scored 15/32 paired successes on a separate cohort but wrongly intercepted a translation request on all 66 pictures. The revised selector retained 15/32 on this reused cohort. On 130 pictures covering both cohorts and the original diagnostic, all 1,560 unrelated-question checks retained ordinary chat. On 260 existing general-test pictures, all 288 question decisions retained their original path. Seven actual singleton replays preserved every generated token, stop and predicted-ink byte, including both timetable turns and the translation question on a dictionary page. [Earlier failure](../evidence/character-chat-v1/result.json) · [Route decisions](../evidence/character-chat-v2/routes.json) · [Newly reserved outputs](../evidence/character-chat-v2/candidate.json)

## Run the reader

Open the chat on the workstation, attach either page, and type a question of your own. For a local command that also saves the model's predicted ink, use the example below from the repository root after installing the chat assets. [Open document chat on lachlanserver](http://127.0.0.1:8182/?model=adaptive)

```bash
python -m research.chat_long_vision '这页是怎么解释字形的？形旁和声旁是什么？' \
  --architecture character-document --device cuda --limit 96 \
  --image evidence/character-chat-v2/desk/full-source.png --ink reply.png
```
