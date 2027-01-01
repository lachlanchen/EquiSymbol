# Reading Traditional Chinese while keeping the printed form

**[Open the reader · 讀繁體](https://lachlan.lazying.art/EquiSymbol/read-traditional.html)** · [Desktop](examples/desktop-zh.png) · [Offline phone view](examples/phone-zh.png) · [Save an actual answer](examples/desktop-zh.eqr)

In the pictured example, the morning meeting is at 海濱圖書館. Change the question to *大家下午去哪裡參觀？* and the reader selects 市博物館 from the same image. The two strips below retain the original print and the predicted glyphs separately. They come from the [first reply](examples/desktop-zh.eqr). This is an interface example. The measured comparison uses different articles and questions.

| Marks cut from the page | Reading in the model's alphabet |
|---|---|
| ![Selected marks](examples/desktop-zh-source.png) | ![Reading](examples/desktop-zh-view.png) |

## What changed

In an [earlier screenshot sample](../museum-screens/) many Traditional characters were displayed correctly only when typed. We allowed a single visual address to stand for a pair of forms. One learned direction and bias split its probability. This costs **193 additional parameters** for 1,834 new shapes. The full camera has 2,019,967 learned parameters and the updated system recognizes 10,120 print classes. Training adjusted the camera as a whole. At the next boundary, 2,475 correspondences from [OpenCC](https://github.com/BYVoid/OpenCC) let the reader give both forms one language address. The answer retains the form seen on the page. A form can have multiple meanings. The table cannot resolve a sentence-dependent distinction on its own.

[Training](camera.json) kept the question reader fixed and started from the [released camera](../open-reading/). We added 49,152 CMRC training excerpts with spelling changes and 16,384 coverage strips. Across 8,192 updates the camera saw 786,432 lines, half drawn from the original English and simplified Chinese material. Training took 162.94 s on an RTX 4090 D with 39.47 kJ measured at the board and 12 GiB peak allocated. The [export](export.json) uses 3,807,904 compressed bytes for the updated camera and tables. The browser downloads the original 52,359,239-byte model alongside an HTML file of 5,242,415 bytes. The [saved file](browser.json) occupies 75,054,408 bytes.

## Can two questions about one page retrieve different answers?

Both inputs were printed in AR PL UMing. Each of 123 [DRCD](https://github.com/DRCKnowledgeTeam/DRCD) development articles contributed a passage with two questions and disjoint short answer spans. We report normalized exact answers in the original script. Both counts articles on which each answer was exact. Errors are full character edit rates. The last column counts exact answers to the 92 questions with an added form in a reference.

| Input and method | Page error | Question error | Exact /246 | Both /123 | F1 | New form /92 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 11.27% | 12.03% | 60 | 8 | 51.0% | 0 |
| Shared language address | 11.27% | 12.03% | 74 | 10 | 59.2% | 0 |
| Updated camera | 1.49% | 2.36% | 88 | 19 | 58.4% | 23 |
| Both changes | 1.49% | 2.36% | **134** | **38** | **73.3%** | **43** |
| Typed | — | — | 95 | 19 | 60.9% | 27 |
| Typed with shared address | — | — | 146 | 44 | 75.2% | 47 |

With both changes, 80 questions gained an exact answer and six lost one. The gain was 30.08 percentage points (95% paired article interval 23.58 to 36.59). Using the other question's answer on the same page yielded one exact answer in 246. Page edits fell on all 123 articles, from 6,552 to 865 across 58,116 characters. There were 130 remaining question edits in 5,504 characters. The new camera includes additional training as well as more classes. This comparison cannot attribute the increase to its parameterization alone.

On the **previously used** image sets, simplified Chinese changed from 164 to 162 exact out of 256 (−2.73 to +1.17 points) and English from 202 to 204 (0 to +1.98). We retain the earlier default and offer a separate Traditional Chinese option. The reader selects a short passage. It can still highlight unrelated words if a question lacks an answer.

## Reproduction and scope

The [design](protocol.md) preceded enrollment. From 1,000 development passages, the existing reservation check excluded 828. Nine more failed the length or display check. We retained one admissible paragraph per title from the 163 remaining. The [manifest](reservation.json) fixes the sample. No DRCD test question enters the comparison. Earlier studies used this development collection. The inherited multilingual encoder's exposure is unknown. These are typeset passages in a different font from the new training lines. They do not establish performance on handwriting, vertical type or photographs.

* [Fit inputs](strips.json) · [frozen emissions](outputs.json) · [article intervals](score.json) · [independent recount](audit.json). The 10,000 draws resample whole articles with seed 30270205. The recount covers 3,012 answer decisions including the 512 archived controls. All 2,500 newly emitted two-layer glyph packets reopened. This verifies preservation of the chosen marks, including incorrect choices.
* [Lean derivation](../../../research/formal/ScriptTwins.lean) · [kernel receipt](kernel.json). The split conserves probability before deciding. Merging repeats first can lose a different mark that shares its address.
* [Application tests](browser.json) · [source](../../../research/script_twins/) · [offline instructions](../../../docs/read.md). Desktop Chromium and a mobile viewport with networking disabled each reproduced the same six example packets and four prior development decisions. The examples use ordinary controls. A phone viewport emulates screen size, without measuring a physical phone.
* The release uses [OpenCC-Python](https://github.com/yichen0831/opencc-python) for correspondence data. The offline file includes attribution and licence texts. See the [DRCD paper](https://arxiv.org/abs/1806.00920) and the [earlier reader](../open-reading/) for additional provenance.
