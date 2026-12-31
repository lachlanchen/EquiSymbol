# Choosing a reader from the ink on the page

The page-based switch recovered 617 complete answers on 1,056 questions. Always using the general reader recovered 613. A four-answer lead on this mix is uncertain. The paired 95% interval spans −1.80 to +2.56 percentage points. The switch used 15.3% less board energy than the general reader and retained 438 answers from Lines. It remains an optional workstation mode.

[Plan](protocol.md) · [Sources](source.json) · [Predictions](emit.json) · [Return checks](seal.json) · [All grades](result.json) · [Recount](check.json) · [Running the command](application.json)

## What the page decides

A photograph enters a classifier of 13,449 parameters as a 96 by 96 thumbnail of ink. The classifier learned to distinguish two arrangements of print. Its training signals contain no language answers or preferences between readers. A positive score calls [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) on the original page within the input bounds. The other path uses the [Lines reader](../quick-reading/) on the actual marks. An optical refusal or excess length can pass the page to the general model. A novel mark in a valid native answer remains a mark. Inputs with explicit glyph positions go straight to Lines in this version. An ordinary page picture goes through the classifier. All benchmark pages were ordinary pictures.

## Correct complete spellings

| Workload | Asked | Lines | 2B | Switch | Lines calls retained | Coin | Best per case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Document scans | 256 | 8 | 221 | 220 | 1 | 220.2 | 221 |
| Other photographs and screens | 160 | 6 | 102 | 100 | 3 | 100.2 | 104 |
| News and reviews | 256 | 79 | 122 | 84 | 242 | 81.4 | 143 |
| Two screen pictures | 384 | 245 | 168 | 213 | 192 | 206.5 | 279 |
| All | 1056 | 338 | 613 | 617 | 438 | 498.9 | 747 |

Coin gives the expected count if each request went independently to one reader with the same overall fraction of large calls in that row. Best per case credits either fixed reader, using the labels after inference. It is an unattainable control. Printed questions stayed as pictures. Other questions were typed, with the same spelling recovered from glyphs before the companion received text. Each credit requires a complete spelling after Unicode NFKC, case folding and whitespace removal. This common test differs from the original dataset metrics.

| Collection | Requests | Lines | 2B | Switch | Lines calls retained | Coin | Best per case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Captured Doc | 32 | 0 | 26 | 26 | 0 | 26.0 | 26 |
| DocVQA | 256 | 8 | 221 | 220 | 1 | 220.2 | 221 |
| RICO | 32 | 5 | 27 | 27 | 0 | 27.0 | 29 |
| ZH DocVQA | 64 | 1 | 27 | 25 | 3 | 25.8 | 27 |
| en-news | 64 | 40 | 41 | 40 | 64 | 40.0 | 49 |
| en-reviews | 64 | 39 | 35 | 39 | 64 | 39.0 | 48 |
| movie poster | 32 | 0 | 22 | 22 | 0 | 22.0 | 22 |
| reddit | 192 | 120 | 78 | 102 | 96 | 99.0 | 141 |
| wiki | 192 | 125 | 90 | 111 | 96 | 107.5 | 138 |
| zh-news | 64 | 0 | 30 | 5 | 54 | 4.7 | 30 |
| zh-reviews | 64 | 0 | 16 | 0 | 60 | 1.0 | 16 |

| Fixed reader | Gains | Losses | Difference (pp) | 95% paired | Grouping by topic |
| --- | ---: | ---: | ---: | --- | --- |
| Lines | 332 | 53 | 26.42 | [24.15, 28.69] | [24.14, 28.69] |
| 2B | 81 | 77 | 0.38 | [-1.80, 2.56] | [-1.84, 2.64] |

We resampled documents within workload 10,000 times, holding workload proportions fixed. Two screen printings of a paragraph always travelled together. The last interval also groups related Wikipedia paragraphs by article. These are repeated validation workloads from [SQuADShifts](../screen-energy/), [SQuADShifts and M2QA](../two-questions/), [DocVQA](../document-reading/) and [OCRBench v2](../observed-pages/). Earlier results informed this design. A new use can have different failure modes.

## How much can the mix change?

Against 2B, moving up to five percentage points of traffic between workloads can leave a gap as low as -0.95 points. The smallest transfer that erases the advantage is 1.43% of all traffic.

Against Lines, moving up to five percentage points of traffic between workloads can leave a gap as low as 21.86 points. The smallest transfer that erases the advantage is 30.69% of all traffic.

The [shift calculation](sensitivity.md) holds each conditional mean fixed and checks the worst transfer by exact fractions. It is a test of sensitivity to reweighting. The calculation does not model sampling uncertainty or changes within a workload. The English screen task drives the advantage over the general reader. The switch sent 114 of 128 Chinese printed paragraphs to a reader trained to respond to English print. The general reader got 46 answers on those 128 requests and the switch got five. This is a material cost of recognizing the page format alone. The [follow-up](../ink-choice/protocol.md) tests whether the visible shapes of the print help.

## One GPU, both readers in memory

| Path | Requests, s | Blocks, s | Board, kJ | Median, ms | 95th percentile, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lines | 118.32 | 118.32 | 10.86 | 27.00 | 622.74 |
| 2B | 339.70 | 339.71 | 77.70 | 171.59 | 890.17 |
| Switch | 291.25 | 291.25 | 65.81 | 124.95 | 878.32 |

All three paths used the same RTX 4090 and the same weights in memory, 2,159,710,871 parameters in total. Block order rotated through all six permutations. We measured 48 blocks of 22 independent requests on each path. Restoring the models took 10.18 s. Peak allocated GPU memory was 5.07 GiB. Whole-board energy includes other activity. The per-request clock includes input conversion, actual inference, final glyph packets and synchronization. The block clock includes loop bookkeeping. Neither includes writing the archive or displaying HTML.

The CPU check compared the page decision, natural stops, selected ink and source rectangles. It found 0 sign differences and 0 different selected answers. A separate implementation recounted 3,168 scores and four paired intervals. Use `ilm-ask --page-file page.png --ask "What time does the meeting start?" --out reading` on the configured machine. Choose a new directory for each answer. Add `--cpu` for Lines alone. For the clipboard run `ilm-open --quick`. The [image preparation](media.md) and [workstation launch log](launch.md) describe earlier failures and corrections. In the command checks, text, IDs, EQG, EQW and framed PNG returned identical native marks spelling “baker”. All nine answers below used the local 2B reader.

## The live reader

The [browser check](clipboard.json) opened the installed command from an empty directory, first on the GPU and then on the CPU. It completed 50 requests across wide and narrow layouts. All 32 comparisons with the individual command receipts agreed, including the visible answers and the saved glyphs. The check also downloaded the reader's own answer and used that file as a question. A narrow window on this workstation does not test a separate phone.

[Original notice](clipboard/gpu-desktop-notice-0.png) · [Changed notice](clipboard/gpu-phone-edit-0.png) · [Paper count](clipboard/gpu-phone-article-1.png) · [CPU source and proposed glyphs](clipboard/cpu-desktop-print.png)

## Files to inspect

The [application check](application.md) used three existing public pictures. It asked all nine questions, retaining 9 exact spellings. The schedule and the short English line were authored to check the interface. They are separate from the application benchmark. Each link opens a folder with the complete offline result, the pictures and the method record.

| Page | Question | Result | Reader | Match |
| --- | --- | --- | --- | --- |
| [notice-0](examples/notice-0/) | Start | 14:20 | 2B | Yes |
| [notice-1](examples/notice-1/) | Room | 青竹厅 | 2B | Yes |
| [notice-2](examples/notice-2/) | Teacher | 林乔 | 2B | Yes |
| [edit-0](examples/edit-0/) | Start | 16:45 | 2B | Yes |
| [edit-1](examples/edit-1/) | Room | 松风厅 | 2B | Yes |
| [edit-2](examples/edit-2/) | Teacher | 孙岩 | 2B | Yes |
| [article-0](examples/article-0/) | Title | Reading and returning glyphs before transcription | 2B | Yes |
| [article-1](examples/article-1/) | Count | 1,389 | 2B | Yes |
| [article-2](examples/article-2/) | Seconds | 99.84 | 2B | Yes |

[First notice on desktop](examples/notice-0/desktop.png) · [Revision on a narrow screen](examples/edit-0/phone.png) · [Article count](examples/article-1/desktop.png) · [English line](examples/print/desktop.png)

Both the number of parameters and the gain depend on which parts run. The selector skips calls. The general model remains installed and resident. No result here establishes open-ended language ability.
