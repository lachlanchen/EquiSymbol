# Selecting a sequence of drawings from a pictured question

[Open the atlas](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en) · [中文试读](https://lachlan.lazying.art/EquiSymbol/forms.html) · [Inspect the portable reader](reader/) · [Sources](sources.md)

When a reader asks to see 水 in seal script and then in bronze, two decisions matter. Which picture in the question identifies the entry? In which order should the pictures on its page appear? A reader with **476,098 learned parameters** can answer this type of question on a dictionary of 1,628 headings. Users can change a picture while keeping the words around it fixed, or exchange the order of the requests while keeping the pictures fixed.

[![Selecting seal script before bronze on the page for 水](reader/two-forms-en.png)](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.)

## What the reader learns

Both languages enter as strips of 32 by 32 grey cells. A shared projection, two local windows and three attention blocks let one character depend on the entire question. One head points into the strip. Its selected **pixels** must agree with a unique directory entry. The other head scores six pictured field labels and a stop at seven successive positions. A presence bit distinguishes an empty field from an inhabited one. The dictionary supplies the actual drawings and the optional pronunciation and definition. These fields are retrieved. The network learns the address and order. It neither dates the drawings nor generates an etymological account.

We compared two objectives at identical size, initialization, inputs and schedule. One learns independent decisions through the first stop. The other assigns a single probability to an ordered list without repetition, including the empty list. There are only 1,957 lists including their terminal decisions. A repeated address makes a whole list invalid. A locally good score need not produce the best legal list. The [derivation](addresses.md) and [proof audit](axioms.txt) give the shortcut for cases decidable without enumeration.

The [training stream](training.json) comprised 393,216 exercises on 21,168 subject identities, including 20,464 earlier illustrated exercises. Most questions were constructed for the task. We blocked public subjects in training. Shapes can still occur as context or header ink, and 142 blocked glyphs occurred incidentally. Of the 256 assessed headings, 228 also occur in a previous catalogue. This tests a new reader and held subjects within a specified request family. It does not establish transfer to arbitrary questions.

Each terminal state received six passes, 24,576 updates and 125,110,818 question cells. On one RTX 4090 D the [independent](../../../../models/chronicle/independent/fit.json) and [joint](../../../../models/chronicle/joint/fit.json) fits took 270 and 274 seconds, with 1,248,758,272 peak allocated GPU bytes each. Either FP32 state occupies 1,911,344 bytes. Renderers, optical weights, vocabulary images and the dictionary are additional deployment costs.

## Complete answers

Every answer must point at the requested position, reach the correct heading, obey the full order, stop and deliver the expected pictures or missing fields. Counts use the primary serif edition. The [frozen roster](reservation.json) includes 96 families with three drawings, 96 with two and 64 with one. Five requests per language share each heading.

| Training and decision rule | English / 1,280 | Chinese / 1,280 | Bare head / 256 |
|---|---:|---:|---:|
| First matching glyph and fixed order | 396 | 106 | 256 |
| Independent, local choice | 1,045 | 1,163 | 255 |
| Independent, legal list | 1,057 | 1,163 | 255 |
| Joint, local choice | 237 | 474 | 233 |
| Joint, legal list | **1,241** | **1,170** | 254 |

Joint training and legal decoding together exceeded the fixed reader by 66.0 percentage points in English (paired family 95% interval 64.4 to 67.6) and 83.1 in Chinese (80.7 to 85.5). Relative to independent training with local decoding the gains were 15.3 (13.5 to 17.1) and 0.55 (−0.86 to 1.88). **The two-language superiority test failed.** Joint scores used as local choices performed poorly. A bare heading alone was easiest for the fixed reader.

* All four combinations of subject and ordering were right in 249/256 English and 250/256 Chinese families with joint inference, against 164 and 246 with independent inference. In simplified variants the joint reader returned 424/450 complete answers.
* On absent entries the joint reader served 14/1,056 incorrect entries. All were in Chinese questions. On present entries, removing the subject ink or erasing the whole question gave zero complete answers. Rotating labels together with their pictures kept the returned bytes in 2,816/2,816 cases. Moving just the payloads kept all 2,425 tested plans stable and changed the served pictures on all 2,326 delivered cases.
* With both sides printed in sans serif, complete answers fell to 1,185/1,280 and 1,069/1,280. With sans questions and a serif directory, counts fell to **24 and 22**. Only five bare headings matched. Exact matching at the dictionary boundary is the main obstacle here.
* On the [separate optical test](camera/), learned neighbours often retrieved plausible pages. Neither neural encoder passed the acceptance criteria for recaptured pictures and drawings from a second collection. The atlas leaves unknown shapes intact and shows visual suggestions separately.

## Cost of returning addresses

On the earlier illustrated archive, all 128 two-turn questions and 64 additional one-sentence presentations yielded the correct common fields. For the 128 earlier questions the archived [illustrated writer](../../illustrated/) and this selector both retained the name, both drawings and the stop. The earlier writer also produced language and pronunciation. These prompts have been used before.

The [clock comparison](cost.json) records 169.306 s of archived GPU work against 1.457 s for the warm selector on **one CPU core**, a ratio of 116.2. The CPU median was 10.94 ms per request (95th percentile 17.96 ms). The cold process took 5.33 s, including 4.09 s to open the archive. All six passes agreed. The 79.5M-parameter writer and 0.476M-parameter reader run on different devices and deliver different fields. These numbers measure the benefit of specializing an interface. They do not estimate a general language speedup or a matched-device advantage from the training objective.

## Check the results

The [study plan](comparison.md), [fit](learning.md), [interventions](delivery.md), [joint output receipt](freeze.json) and [scores](result.json) specify the comparison. [Public case decisions](address_scores.jsonl.gz) cover 36,372 presentations. The [independent count](recount.json) includes another 192 from the restricted archive, 182,820 method records and 118 paired intervals in total. A [public-only check](public-check.json) runs from the repository root.

```sh
python -m research.validate_form_ablation 53f39a43fec2ff18974ea809857ae2d9cab63dff818be8da288d816ae6e3732d
```

The [public image inventory](plates.json) links the individual source records. The 3,476 drawings are modern representations of early forms from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters). Labels follow that collection. The pronunciations and English definitions come from [Unicode 17.0 Unihan](https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip). See the atlas source panel for the licence and credits. The [46-byte selection packet](wire/) needs the same edition and input for reconstruction.
