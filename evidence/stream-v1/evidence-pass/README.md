# Should the reader quote this page?

[Open the optional reader](https://lachlan.lazying.art/EquiSymbol/read-evidence.html) · [Printed question](examples/desktop-en-original.png) · [Changed question](examples/desktop-en-changed.png) · [Offline Chinese view](examples/phone-zh-original.png) · [Study plan](protocol.md) · [Proofs](theory.md)

The reading group goes to a museum. The passage says where the group meets on Tuesday. It never says who founded the museum. In this example the same reader can pick a plausible phrase for either question. A second learned decision kept the first reply and withheld “City Museum” on the second. Select **Inspect withheld quotation** to see the original proposal. The downloaded glyph file still has both its cutouts and the model's spelling.

**The strongest evidence is in English.** On external Chinese questions only 19 of 179 displayed replies matched an accepted answer. This edition is an experiment. A highlighted quotation can be wrong even when the page contains an answer. Check names, numbers and relationships against the original. The [direct quotation edition](../../../docs/read.md) remains available.

## Does the decision depend on the question?

We used 128 English pages from 35 development articles and 128 pages from the machine-translated collection, also covering 35 articles. Each page was paired with two questions. The study gave the model separate printed PNGs of the passage and question. One question had a recorded answer. The other had none. Both counts pages with an exact normalized answer and a correct refusal together. DuReader Checklist supplies separate, native Chinese questions from different pages.

| Collection | Rule | Shown | Exact of 128 | Declined correctly of 128 | Both of 128 | Balanced |
|---|---|---:|---:|---:|---:|---:|
| English | Always quote | 256 | 98 | 0 | 0 | 38.3% |
| | Span confidence | 198 | 86 | 32 | 19 | 46.1% |
| | Joint mode | 132 | 85 | 101 | 67 | 72.7% |
| | Learned support | 144 | 89 | 95 | 71 | 71.9% |
| Translated Chinese | Always quote | 256 | 46 | 0 | 0 | 18.0% |
| | Span confidence | 216 | 45 | 21 | 5 | 25.8% |
| | Joint mode | 146 | 41 | 83 | 25 | 48.4% |
| | Learned support | 164 | 42 | 75 | 22 | 45.7% |
| DuReader | Always quote | 256 | 20 | 0 | — | 7.8% |
| | Span confidence | 148 | 16 | 70 | — | 33.6% |
| | Joint mode | 148 | 17 | 74 | — | 35.5% |
| | Learned support | 179 | 19 | 53 | — | 28.1% |

Balanced success gives equal weight to exact positives and correct refusals. **Always declining scores 50%** on this measure, with no exact positives and no complete pairs. Learned support beat this rule in English by 21.9 percentage points (95% interval 14.5 to 29.3). It fell short in translated Chinese by 4.3 points (difference −10.3 to +2.0) and in DuReader by 21.9 points (−27.0 to −16.4). The joint mode had higher point estimates of balanced success than learned support on all three collections.

Against always quoting, learned support gained 33.6 points in English (28.4 to 38.4), 27.7 on translated questions (23.5 to 32.0) and 20.3 on DuReader (16.0 to 24.6). Against the threshold on conditional confidence, complete pairs improved by 40.6 points in English (30.4 to 50.8) and 13.3 in Chinese (6.3 to 21.0). The intervals use 10,000 paired draws of whole articles, stratified by label for DuReader. These are development results. Exact matching may reject defensible wording.

## What did the reader give up?

On all 512 old positive questions it proposed the exact same glyphs and boundaries as the original model. Its release decision kept 176/202 previously correct English replies and 163/164 previously correct Chinese ones. Thus asking for support hid 26 correct English answers and one correct Chinese answer. The corresponding numbers of replies shown were 220 and 252. This loss is why the app keeps the original suggestion available.

## Training and checks

We reused the page image reader and boundary head. The second path starts after the eighth context layer and updates four projections in each of the remaining four layers through rank-32 factors. The score comes from the first position. The 786,817 trainable values include that last classifier. The deployed update takes 1,469,195 bytes in addition to the reader. We trained on 207,779 questions with 58,870 same-page pairs over three full passes, 19,602 optimizer steps. The RTX 4090 D board interval was 226.47 seconds and 66.08 kJ, with a peak 3.40 GB allocated. The whole-board counter includes other activity on that card.

Each threshold keeps at least 92% of the correct proposals per language on 384 calibration questions per language. The shared threshold 0.04613 retained 281/303 correct English proposals and 130/141 Chinese ones. Calibration articles were held out of this update. The inherited model had seen positive training examples. The development material has training overlap screens described in the study plan. Earlier studies used some of these collections. Complete absence from pretrained weights cannot be established.

[Sources](reservation.json) · [Schedule](course.json) · [Fit](fit.json) · [Export](export.json) · [Calibration](calibration.json) · [Outputs](outputs.json) · [All policies and intervals](score.json) · [Independent recount of 1,280 decisions and 52 intervals](audit.json) · [Browser check](browser.json)

The browser test used the same downloadable page on desktop and an offline mobile viewport. For the first available accepted and withheld case in each of the three collections, both exports reproduced the scored answer file byte for byte after inspection. The app's two authored examples have no stored answers. The public screenshots show those examples. The test transcripts and reference passages stay private.

Data and methods include [SQuAD 2.0](https://aclanthology.org/P18-2124/), its [machine translation](https://huggingface.co/datasets/real-jiakai/chinese-squadv2/tree/5ba5df5f19fe63b5a779a17494b51d6a92c4f54b), [DuReader Checklist](https://github.com/baidu/DuReader/tree/master/DuReader-Checklist) and [low-rank adaptation](https://arxiv.org/abs/2106.09685). The distinction between confidence and evidence under a change in domain also arises in [selective question answering](https://aclanthology.org/2020.acl-main.503/).
