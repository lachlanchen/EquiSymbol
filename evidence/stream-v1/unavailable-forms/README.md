# Asking an illustrated dictionary for a historical character

[Atlas](../../../docs/forms.html) · [Read a question](../../../equisymbol/ask_form.py) · [Measurements](result.json) · [Rule](protocol.md) · [Proof](theory.md)

A reader looking for a bronze inscription can easily get an attractive answer from the wrong period. This book has **1,628 characters but only 1,076 bronze examples**. We ask the reader to return the actual drawing or withhold it. A missing entry says something about this particular edition. It cannot establish that a historical form never existed.

## Run locally

The [CPU package](package.json) includes the atlas, the weights of the optical and caption readers and the program. Use Python 3.10 on Linux and the system fonts provided by `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core` on Ubuntu. Install the matching CPU builds of PyTorch and torchvision before the other dependencies if you have no use for CUDA. No GPU, server, model hub or credentials are needed to ask a question.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git form-reader
cd form-reader
git show HEAD:forms-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python -m pip install -r requirements-forms.txt

python -m equisymbol.ask_form --text '请给我看“濼”的甲骨文。' --out first
python -m equisymbol.ask_form --text 'Please show the Spring and Autumn form of 濼.' --out second
```

Open `first/index.html` or `second/index.html`. Inspect the printed question, heading, highlighted source and the link to the original drawing. A quoted reply includes `answer.png` and the lossless glyph stream `answer.eqg`. A withheld reply has neither. Every call saves the input and a machine-readable decision in `result.json`. Choose an empty directory each time.

You can also pass a picture of a printed question with `--image photo.png`, the saved question layout with `--layout first/input`, a glyph packet with `--glyphs FILE` or token IDs with `--tokens FILE`. These switches all supply the question. The command expects the name of a form, not a request for a history in prose.

The four printed questions in the [package check](package.json) use the first correct return and first correct rejection in each language. Each reproduced the same opening, decision, ink and box by all five routes. The supplied picture for this check is a rendering of the same question. Use `--layout first/input` to replay the exact layout. A new photograph can give a different reading.

## 中文使用

按上述步骤安装。输入问题即可，无需上传图片。第一个命令询问「濼」的甲骨文。第二个命令询问同一个字的春秋文字。打开输出文件夹中的 `index.html`，核对模型读到的字头和书中每行的名称。点击来源可查看维基共享资源的原图和署名。书里没收录某种字形，不代表这种字形在历史上不存在。

| [正确返回原图](browser/returned-1180.png) | [本书缺图，暂不回答](browser/declined-1180.png) | [字头误读](browser/misread-1180.png) |
|---|---|---|
| ![濼，甲骨文](browser/returned-390.png) | ![濼，春秋文字，本书缺图](browser/declined-390.png) | ![把宀读成冖](browser/misread-390.png) |

The two drawings are [濼](https://commons.wikimedia.org/wiki/File:%E6%BF%BC-oracle.svg) and [冖](https://commons.wikimedia.org/wiki/File:%E5%86%96-oracle.svg) from Wikimedia Commons, marked public domain in the edition. The last example asks for **宀**. Crossing a lookup boundary can turn a small visual error into an entirely different drawing. A [failed opening](browser/failed-390.png) produces a separate status.

## Which picture belongs on the page?

A [small title reader](../visual-quotation/) opens the page. A second network compares the pixel question with captions. The unguarded reader, `--policy raw`, chooses among the visible fields. The default `--policy strongest` also scores the names of the missing fields and withholds the image unless its score beats every missing caption. Those captions use the same print. No missing drawings are supplied. The policy changes no trained weights.

We asked for each of six forms of every character, in English and Chinese. Each language has one fixed sentence frame. The [questions](questions.jsonl.gz) and [source addresses](goals.jsonl.gz) precede scoring. A correct reply requires the right page, period, picture address and lossless glyph. A successful rejection requires the right page and an explicit decision to withhold. A failure to open counts as an error.

| Input | Present, right picture | Missing, correct rejection | False returns on missing requests, before → after | Balanced accuracy |
|---|---:|---:|---:|---:|
| English print | 3,464/3,476 | 6,275/6,292 | 6,278 → 0 | 99.69% |
| Chinese print | 3,465/3,476 | 6,273/6,292 | 6,276 → 0 | 99.69% |
| English damaged print | 139/141 | 241/243 | 241 → 0 | 98.88% |
| Chinese damaged print | 141/141 | 241/243 | 241 → 0 | 99.59% |

No correct original reply was lost. In ordinary print the reader still issued five incorrect pictures on requests with an available answer. It failed to open 24 pages in each language. The balanced score weights the two columns of conditional success rates equally. Its increase over the unguarded reader was 49.86 percentage points in English (paired 95% interval 49.74 to 49.97) and 49.85 in Chinese (49.70 to 49.98). The [independent check](recount.json) covered 20,304 decisions, 20,250 original returns and 28 intervals. Damaged print uses the first 64 hash-ranked titles in an alternative typeface with simulated damage.

### Can a rule simply reject certain periods?

Three headings have no picture anywhere in this book. In a [supplement planned after counting the inventory](within-protocol.md), we kept only oracle bones, bronze and seal script. These have 814, 1,076 and 1,586 entries respectively. There are 1,408 remaining missing cases per language. Give a rule the true requested period and let it choose in hindsight whether to return the original answer or decline for **each period**. On this subset that rule scores at most 71.13% in English and 71.11% in Chinese. The reader scores 99.72% and 99.70%. Its advantage is 28.59 points in each language (95% intervals 27.85 to 29.38 in both), fitting the comparison anew on each resample of titles. See the [counts, actions and intervals](within.json).

Caution is warranted. The same titles, captions and drawings may have been used earlier. The atlas supplies all answer content. The model was tested on two fixed styles of request, where it can often read the name of a period directly. The [wider test](../visual-quotation/#where-the-smaller-reader-fails) found only 42 of 128 paired successes on other questions about Chinese forms. These results cannot establish performance on arbitrary questions or the historical authenticity of any attribution.

### Do all missing captions describe the same reply?

For a correctly identified page and a calibrated distribution over requested periods, the best single decision under ordinary accuracy compares the largest visible probability with the **sum** of all missing probabilities. [Lean](../../../research/formal/UnavailableForms.lean) gives a sharp regret bound for using their maximum instead, along with a bound for imperfect probabilities. Here the [pooled rule](pooled.md), `--policy pooled`, gave exactly the same graded outcomes. The theorem does not establish calibration of the trained scores or optimality under balanced accuracy.

## Verification and cost

| Measurement | Observation |
|---|---|
| Serial selection plus glyph encoding | 68.47 ms median |
| Extra caption check | 11.71 ms median |
| Selection, check and encoding for audit | 80.30 ms median, 106.28 ms 95th percentile |
| 20 fresh command calls | 2.51–3.79 s each |
| Sparse checkout | 202 files, 54,350,590 bytes |

[Warm times](issue.json) start at the question pixels and include encoding the candidate even when withheld for the audit. They exclude load, input preparation and page display. Project bytes exclude Python, libraries and system fonts. The first package check identified a missing dependency for photographs. The package now binds torchvision 0.26.0 alongside torch 2.11.0. The original scores did not change. The check ran in a separate directory on this workstation using its installed dependencies. We have not verified every platform.

The [browser test](browser.json) opened 13 original receipts at each of two widths in offline Chromium. A rapid download pass timed out. With individual clicks spaced apart, all 24 downloads matched the stored bytes. Images and attribution links come from the actual opened pages. The examples show the first cases in each outcome class in the registered order.

[Source inventory](source.json) · [Raw output ledger](outputs.jsonl.gz) · [All grades](decisions.jsonl.gz) · [Browser examples](examples/) · [Fresh process checks](service.json) · [Main result](result.json)
