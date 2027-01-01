# Read a page in English or Chinese

**[Open the combined reader](https://lachlan.lazying.art/EquiSymbol/read-page.html)** · [Desktop example](examples/desktop-tc.png) · [Offline phone view](examples/phone-zh.png) · [Paired glyph file](examples/desktop-tc.eqr) · [Protocol](protocol.md)

Give the reader a paragraph and a question about the paragraph. Both can be text or a picture. To use an earlier reply, open its EQR file or choose **Use as passage**. The top strip keeps the shapes cropped from the page. The lower strip shows the proposed reading. In the authored example, the same question returns 海滨图书馆 or 海濱圖書館 in the script of the page. The [original](examples/desktop-tc-source.png) contains a little adjacent ink. The [reading](examples/desktop-tc-view.png) separates the five characters. Changing the question from morning to afternoon selects [市博物館](examples/desktop-tc-second.eqr).

One executable combines [script handling](../script-twins/), [tilt correction](../slanted-print/) and an [optional support score](../evidence-pass/). They share one set of reading weights. A quotation can be wrong even when every letter was read correctly. Check the highlight. The optional check is more useful on the English collection. It can withhold a correct span or offer an unrelated one.

## What worked after integration

These panels were held out of their original fits and used in earlier development. This check measures what survived integration. MiniLM pretraining exposure is unknown. No training or prompt changes followed the combination. For the first five rows the passage and question were separate pictures. The museum test uses cropped screenshots of real websites, with two questions we wrote per screenshot. The control gives each question another screenshot.

| Print | Exact answers | Both answers right on one page | Median CPU time per request |
|---|---:|---:|---:|
| English | 204/256 | 80/128 | 1.29 s |
| Simplified Chinese | 162/256 | 54/128 | 2.23 s |
| Traditional Chinese | 134/246 | 38/123 | 2.30 s |
| Tilted English | 78/96 | 31/48 | 1.27 s |
| Tilted simplified Chinese | 62/96 | 22/48 | 2.17 s |
| Museum, English | 12/16 | 4/8 | 0.85 s |
| Museum, simplified | 14/16 | 6/8 | 0.56 s |
| Museum, traditional | 12/16 | 4/8 | 0.56 s |

The upright and tilted totals exactly matched their respective separately tested versions. On [museum pages](../museum-screens/) direct answers went from 35 to 38 of 48. All 48 answers missed the original reference on exchange. All 1,814 returned strips kept their glyphs and text on reentry, including wrong replies and control cases. Verification covered 30,295 returned positions, including one unnamed mark. A stored rectangle can include a neighbour or cut through a stroke.

## What happened when an answer could be absent?

Half the questions in each row had a recorded answer. Kept means an exact quotation was still shown. Declined means the reader correctly withheld a proposed answer for a question with no answer on the page. Balanced success averages those two rates. The first two rows pair questions on each page. The Chinese translation is machine-produced. DuReader Checklist supplies separate native Chinese examples.

| Collection | Shown | Kept | Declined | Both | Balanced | Always quote |
|---|---:|---:|---:|---:|---:|---:|
| SQuAD 2.0 | 144/256 | 88/128 | 95/128 | 70/128 | 71.5% | 37.9% |
| Translated Chinese | 164/256 | 44/128 | 75/128 | 24/128 | 46.5% | 18.8% |
| DuReader Checklist | 179/256 | 19/128 | 52/128 | — | 27.7% | 7.4% |

Declining every request gives 50% on all three panels. The check hid 9, 4 and 0 exact answers respectively. It retained 177/204 and 161/162 of the original exact English and simplified Chinese replies on the upright panels. Treat it as an optional cue. The DuReader result is particularly weak.

## Local use

Choose **Save offline** to keep one file, then open it without a server. The public page includes a 5,259,227-byte update and downloads the existing 52,359,239-byte base. These figures exclude the enclosing interface and encoding. The offline HTML takes 77,066,324 bytes. Runtime uses a single 55,562,818-byte pack and a 105,807,328-byte arena. Browser and operating system memory are additional.

With this checkout, its Python environment and Node 22 or later, run the same worker directly. Use a fresh output folder each time.

```sh
python -m equisymbol.coherent_reading --page passage.png --question question.png --out reply
python -m equisymbol.coherent_reading --page reply/reading.eqr --out reread
```

Use `--text` and `--ask` for typed inputs. The optional `--check` can withhold the text from stdout with exit status 3. The proposed glyphs remain available for inspection. Read the file format and limits in the [reader guide](../../../docs/read.md).

The browser opened 14 recorded replies on desktop and the same 14 from a standalone file in a mobile viewport with no network requests. It matched every stored strip, both initially and on reentry. Ten were shown and four withheld with checking enabled. These are software checks on previously seen cases. No physical phone was tested.

[Build](export.json) · [Responses](outputs.json) · [Source pixels](verification.json) · [Scores](score.json) · [Independent recount](audit.json) · [Page](site.json) · [Browser](browser.json)
