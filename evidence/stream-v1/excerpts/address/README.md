# Finding the subject before writing an illustrated answer

A one-pass lookup recovered 28 additional complete Chinese question pairs on the reworded set. On the earlier Chinese questions the same change lost 14 pairs. The wording of the question matters even when the requested entry is unchanged.

The [subject reader](../../../../radial/stream_subject.py) chooses a contiguous run in the picture of a question. Each cell has a position. The reader scores all permitted intervals jointly, checks the selected pixels and their exact reading, and makes one literal query to the local library. The quotation-first [editor](../position/) sees the original question and the article it found. It writes text and draws from the article by address. The page can be missing, and a model can put an authentic spelling beside a wrong explanation. A miss counts as a failure. There is no second search.

## Full answers on the same entries

A complete pair has the right entry, name, pronunciation, both requested quotations, corresponding original drawings in order and a natural stop. Quoting the full competing answer fails the test. The table counts subjects for which the **two distinct questions both succeeded**. The last two rows concern a single conversational request. Both columns use the same trained writer.

| Question set, 320 entries | Generated title | Title from question | Difference in percentage points, paired 95% interval |
|---|---:|---:|---:|
| Earlier English | 249 | 282 | +10.31 [7.19, 13.75] |
| Earlier Chinese | 272 | 258 | −4.38 [−8.13, −0.94] |
| Reworded English | 285 | 286 | +0.31 [0, 0.94] |
| Reworded Chinese | 253 | 281 | +8.75 [5.63, 12.19] |
| Conversational English | 289 | 289 | 0 [0, 0] |
| Conversational Chinese | 283 | 280 | −0.94 [−3.44, 1.56] |

The [comparison](design.md) fixed the two reworded rows as primary. In Chinese the number of subjects for which both questions fetched the right article rose from 281 to 310. There were 30 newly complete pairs and two losses. In English, getting both articles right rose from 318 to 320, with one new complete pair. We resampled whole subjects 10,000 times. The English lower limit is zero. These are previously studied entries with new wording. They say little about unknown subjects.

With a selected title, both ordering commands succeeded on 226/256 English and 181/256 Chinese entries, compared with 226 and 133 with a generated title. With the right article supplied, the earlier picture editor still wins in English, 249 versus 226. On the dictionary test the continuation answers 43/64 paired entries, behind the starting quotation editor at 57. These failures rule out a default change. Full measurements include the two comparison writers and the development dictionary.

## What the method costs

The [lexical reader](../../visual-selection/fit-lexical.json) adds 2,845,858 parameters to a shared 79,524,480-parameter language model. The editor has 1,357,698 parameters and the [picture reader](../dispatch/load.json) has 264,864. These parts total 83,992,900 parameters. The local library, type and spelling tables, image files and optional input cameras require additional storage. The independent model supplies all decisions here.

On one RTX 4090 D, [selection](locations.json) took 9.21 seconds for 4,608 questions. Consultation took 26.47 seconds for 819 distinct lookup operations with reuse. The full stage took 64.10 seconds. The [quotation-first run](early.json) regenerated all 4,608 replies in a separate 480.28-second job, including setup. Of these 4,587 stopped naturally and 21 reached the cap. The [outputs](freeze.json), [comparison](result.json) and [separate recount](recount.json) cover 13,824 decisions over three editors. Original questions and full reply records stay local.

## An editable intermediate page

On an installation with the [illustrated reader](../../illustrated/) and the trained checkpoints, add `--locate-subject 9fb82b94564903810a80320f0a28e92d4e5b1ec47eb871f71db77103c126843f` to the launch options for `python -m radial.stream_desk`. Open [subject selection](http://127.0.0.1:8180/?mode=reference&writer=subject) on that host. Enter a question that includes the word to look up. Under the reply, open the source in the editor, replace a drawing with a local image and ask again with the edited drawings. The browser marks the result as edited. Historical labels may be wrong. A normal submission restores the original entry.

The [live check](browser.json) replayed the first complete and incomplete responses in each language on both question sets. All eight selected intervals and replies matched their saved counterparts, including the errors. CPU reply times ranged from 2.11 to 9.77 seconds. On two cases the screen used an alternate font rendering for additional characters. We reassembled the original packets from the action stream and checked the rendering separately. Counting every unencoded rectangle as a historical drawing would have misclassified those extra characters.

For a separate example, the question “水这个汉字是如何演变的？” led to 水, an excerpt attributed to [Wiktionary contributors](https://en.wiktionary.org/wiki/水#Glyph_origin), and three drawings from [Hanziyuan](https://hanziyuan.net/#水), entry E05729. The pronunciation came from Unihan. We replaced the first returned drawing in this example and in each of the four complete replies above with a different 75 × 79 pixel test pattern. All five replies carried the new image exactly. In the example, the caption 甲骨文 stayed in place even after the drawing changed. Preserving a drawing does not validate the historical attribution. A fresh submission gave the original packet again.

The [checker](../../../../research/check_stream_title_desk.py) verifies the original output, rendered surface, source references and changed ink. The first two attempts assumed that every unnamed cell was an illustration or that the font view was identical to the action stream. Both assumptions failed on the same English reply. Correcting the checker left model output and the research scores unchanged.
