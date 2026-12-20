# Returning the drawings in the requested order

[Study design](protocol.md) · [Learning rule](method.md) · [Mathematics](order.md) · [Measurements](result.json) · [Browser](browser.json)

A reader can have the right set of illustrations and still give the wrong history. On a supplied page, reordering the previous writer's own selection raised the number of correct pairs from **5 to 111 of 256**. Each pair requires the complete sequence of original drawings in both requested directions, with a stop after the last. The improvement was 41.4 percentage points (95% paired interval 35.9 to 46.9). Every occurrence, omission and repeated drawing in the original selection remained fixed.

The full task also requires the reader to understand a photographed question and open the right page. The new system managed **111 of 256** when it had to recognise the task and **127** when the user selected the history operation. The older reader managed **3**. The two occurrences of 111 have different meanings and need not include the same questions.

## How the reading works

The [question network](../../../equisymbol/visual_dialogue/visual_order.py) proposes the printed subject, a direction and whether the task concerns a sequence at all. A recognised subject opens an entry in the local collection. A second network sees the ink in the captions beside the original drawings. It predicts inclusion and ranks the selected pieces, changing the sign of the ordering score for the opposite direction. It can return a drawing even if the writing system has no assigned computer code for it. These are the stages listed in the collection. The model cannot infer archaeological dates from a drawing.

We used [49,152 rendered questions and 4,096 page layouts](training.json). The evaluation uses 128 further families with three to six stages and separate [request wording](../../../research/illustrated_order/requests.py). Training and evaluation share caption vocabulary and page design. No training family, title, full question or rendered question photograph occurred in the new panel. The earlier families remain in a separate, explicitly reused comparison.

| Where the reader starts | English | Chinese | Both languages combined |
|---|---:|---:|---:|
| Earlier writer, question photograph | 3 | 0 | 3 |
| Reorder its answer from that photograph | 53 | 19 | 72 |
| Select and order after its heading choice | 68 | 25 | 93 |
| New reader, identify the task | 88 | 23 | 111 |
| New reader, history selected explicitly | 99 | 28 | 127 |
| Select and order on supplied page | 102 | 35 | 137 |

Each language contributes 128 pairs. We sampled the entire four-question family in each of 10,000 bootstrap draws. The automatic reader gained 42.2 percentage points over the earlier writer (37.5 to 46.9). The earlier writer produced each of the [control answers](controls.json) before [joint closure](freeze.json). After closure the scorer checked each saved sequence against the original marks. Neither a right multiset nor a correct textual label alone counts.

## Where it fails

* The new reader identified 468 of 512 headings. Given both the page and the task, it recovered the correct multiset in all 512 trials. It gave the right direction for both questions on 102 English and only 35 Chinese pairs. The result on supplied pages fell from 137 to zero with the captions covered.
* The task decision was correct on 465 of the 512 history questions. The full CPU path remained at 111 pairs when rows moved and when one internal stage was removed. All three measurements missed the required half. With no drawings left, the selection mechanism stopped immediately in all 512 cases.
* Automatic routing diverted 44 of 384 older word requests and 18 of 512 older sign requests. Complete word pairs fell from 162 to 136 of 192. Complete sign pairs fell from 134 to 125 of 256. The lower limits on retention were −18.2 and −6.25 percentage points. Both missed the required −5.
* In [Chromium](desk.md) the experimental reader returned both orders for ten of the twelve familiar characters. Six characters occurred in the library training set. On 水, one question produced no legible subject and the other opened 氷. Both questions for 木 opened 术. Typed input, the corresponding token IDs and the saved glyph stream agreed. The first test stopped when the browser refused an evaluated wait expression. The completed run waited on the actual controls with the same browser policy.

The [fit](fit.json) took 27.9 seconds for the caption network and 206.8 seconds for the question network, with 53.0 kJ on the whole GPU board during the measured interval. The 102,290 and 998,254 parameters occupy 4,436,040 bytes in the saved file. The deployed reader also uses a 15,476,168-byte shape table and the local book collection. Those sizes exclude the language model and the earlier reference reader used in comparisons. The first explicit browser answer took 176 ms inside the local exchange. The median of the remaining 23 requests was 80 ms on one CPU core.

## Inspect the experiment

The previous default remains in place. This optional command uses the local trained state and the installed library. It preserves every returned original even on a wrong heading.

```bash
python -m equisymbol.timeline \
  --result 8ba64f8a491b96de04855a8502ff66131d8ed15fbc0dc520ebf8f378d9f4cc85 \
  --experimental serve
```

The next useful test is whether a reader can associate a requested direction with an ordered stream in another language or on another page. Repeating the same caption exercise cannot answer that question.
