# Questions with and without a page

[Launch guide](../../../docs/illustrated.md) · [Plan](protocol.md) · [Choice of tasks](release.json) · [CPU](cpu.json) · [On-device trial](trial.json) · [Desktop replay](installed.json)

One local writer supplies two more choices. Give it a short question without a page, or ask it to compare several calculations before showing one. The desktop retains the quick CPU reader, extraction from a page, selection of a drawing, translation and a single worked solution. The larger tasks share one projected [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) body. The camera, paired glyph representations and selected learned updates run locally.

## On the workstation

Start `ilm-glyph-studio` to open the application, or `ilm-glyph-studio --no-open` to print the loopback address. Closing the foreground command releases the writer. The first question that needs the language model can take much longer than a subsequent question. Quick quote and Read only remain available on the CPU while a training job holds the card.

Choose **Ask a page** when an answer should be tied to a passage. Submit a picture, type, or supply paired glyphs. **Ask directly** uses the same body with the fitted [short-answer update](../direct-questions/) and supplies no source. It gave an exact answer to only 94 of 768 printed requests in that comparison. The information may be wrong.

**Compare solutions** uses the same weight file as the ordinary step writer. It takes nine paths and keeps the first complete strip with the most popular valid numeric field. If none qualifies, the reader keeps the initial path. Inspect the visible [working and stops](../calculation-paths/) before trusting a number.

[![Nine worked replies, the selected answer and both sets of marks](installed/installed-solutions-en.png)](installed/installed-solutions-en.png)

The [joint choice of letters and pictures](../mixed-quotes/) did not meet its requirements. Select a drawing explicitly on an illustrated line.

## Application examples

Each row is an actual response from the larger model. For the transit and pool questions, the browser shows a cited strip in [the recorded screenshots](installed/). These are authored checks. The times are seconds from the button to the returned result, including first use when it occurs. They exclude separate file replay.

| Request | Task | Returned | End | Seconds |
| --- | ---: | ---: | ---: | ---: |
| When will the indoor pool reopen? | answer | 30 July | eos | 40.103 |
| 北站的接驳车几点出发？ | answer | 八点 | eos | 0.160 |
| What is the largest planet in the Solar System? | recall | Jupiter | eos | 0.186 |
| 太陽系中最大的行星是哪一顆？ | recall | 木星 | eos | 0.151 |
| 太阳系中最大的行星是哪一颗？ | recall | 木星 | eos | 0.203 |
| The library has 14 boxes of 8 books each. It lends 37 books. How many books are left? | paths | 14*8=112; 112-37=75 &#124; 75 | eos | 0.931 |
| 书店有18盒铅笔，每盒12支。上午卖掉59支后，还剩多少支铅笔？ | paths | 18*12=216; 216-59=157 &#124; 157 | eos | 0.710 |
| The reading group meets at the Green Street Library every Tuesday. On Friday the same group meets at the City Museum for a short tour. | translate | 读书会每周二在格林街图书馆举行。 同组人周五在城市博物馆举行短途参观。 | shown | 0.695 |
| The library has 14 boxes of 8 books each. It lends 37 books. How many books are left? | work | 14*8=112; 112-37=75 &#124; 75 | eos | 0.489 |
| 书店有18盒铅笔，每盒12支。上午卖掉59支后，还剩多少支铅笔？ | work | 18*12=216; 216-59=157 &#124; 157 | eos | 0.478 |

## Replay at a batch size of one

| Action | View | Total | Ran | Reused | Same input | Same output | Same stop | All fields |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paths | picture | 12 | 12 | 0 | 12 | 9 | 12 | 3 |
| recall | picture | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| recall | typed | 12 | 12 | 12 | 12 | 12 | 12 | 12 |

All 24 short answers matched the earlier batch. Each was the same again on passing back its question as a paired glyph file. For arithmetic, the same problem, seed and sample index did not always give the same trajectory in a batch of one. Of 108 attempts, all stops and 84 strips matched. The same path index was chosen for 11 of 12 problems and the chosen strip matched for nine. Only three problems agreed in every detail. The ordinary interface uses sample group zero. A [separate check](../ordinary-work/protocol.md) measures this choice directly.

## Cost and availability

The CPU service was ready to receive loopback requests after 5.20 s. The installed foreground application announced its address in 1.25 s. The first two larger controls, including model opening, took 42.2 s in a separate process. Its peak allocated GPU memory was 9.59 GiB. Each stage used one CPU core per foreground application and disabled swap. Browser checks used desktop and narrow desktop viewports. The latter emulates the screen size of a phone.

A response can be reproducible and still be false. A code point may also be missing even where a mark survives in the saved file. Inspect the two layers side by side.

The first browser check expected the location overlay for a typed passage. A typed entry has a citation image but no source photograph. The revised [test](../../../research/field_studio/browser.py) decodes the displayed citation, checks its bytes and verifies the selected inspection tab. It requires a location overlay when a photograph is present. The tests ran again from the CPU check onward with the same model and examples. No arithmetic decision or answer was changed by this correction.
