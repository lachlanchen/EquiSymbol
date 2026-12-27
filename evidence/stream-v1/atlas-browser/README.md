# A character atlas that runs in your browser

**[中文试用](https://lachlan.lazying.art/EquiSymbol/eyes/)** · **[Try in English](https://lachlan.lazying.art/EquiSymbol/eyes/?lang=en)** · [Reopen a drawing](https://lachlan.lazying.art/EquiSymbol/marks.html)

[![Two historical forms of 馬 returned by the browser](screens/zh-first.png)](screens/zh-first.eqg)

Type a question about the illustrated forms of one Chinese character, open a printed question as a picture, or use a saved EQG question. Look at the box on the question. Is it around the character you meant? The model reads the names of the scripts in order and looks for their pictured captions on the corresponding page. You can save a PNG or save both marks separately in one [EQG stream](screens/zh-first.eqg). Each drawing links to its source. [Compare another character](screens/zh-1.png) or [check the phone layout](screens/en-first.png).

This is an experimental visual reader of one illustrated book. A successful match does not explain the history of a character. A wrong selection can yield a confident and plausible picture. In the [bilingual experiment](../point-and-read/) it missed the required Chinese accuracy. After we removed the character, it still gave 54 incorrect replies. Compare the visible selection with your question before relying on it.

## What runs locally

The 14.13 MB initial package includes the trained 247,430-parameter network, 3,232 title templates, a printer, the glyph codec, and pictures for 1,628 headings. The client uses WebAssembly SIMD and JavaScript. In our tests it processed all questions with the network disconnected after loading. No server handles the images. See the [source](../../../docs/eyes/), [licences](../../../docs/eyes/notices.txt) and [build recipe](../../../research/atlas_browser/). To serve the same files locally from the checkout, use `python -m http.server 8080 --bind 127.0.0.1 --directory docs` and open [the local atlas](http://127.0.0.1:8080/eyes/).

## Implementation check

| Input | Total | Same final decision as Python | Issued | Median ms |
|---|---:|---:|---:|---:|
| Standard photo | 576 | 576 | 354 | 39.4 |
| Serif photo | 576 | 576 | 338 | 38.7 |
| Character erased | 384 | 384 | 54 | 54.4 |
| Typed | 576 | 576 | 354 | 39.8 |

Each match requires the same heading or rejection, status, and ordered raw image values, including alpha. The complete input strips, caption lists and inspected frame indices agreed in all 2,112 comparisons. A separate Python process recovered the constituent pictures from all 1,100 nonempty packets. The maximum absolute mass difference was below 0.00000064. Matching the decisions includes matching mistakes. This comparison repeats existing questions and introduces no new accuracy estimate.

The first local load took 895 ms. A warm photograph took a median of 41.6 ms from decoded pixels to reply in the worker on one host core. Download, browser launch, interface rendering and time to choose a file are separate. Desktop and phone-sized Chromium tests covered 14 responses with networking disabled after startup, including two missing requests and twelve picture pairs. The phone test uses a small viewport on the same computer.

[Plan](protocol.md) · [Build sizes](build.json) · [Requests](issued.json) · [Decisions](outcomes.jsonl.gz) · [Paired comparison](result.json) · [Differences](differences.json) · [Interface and returned pixels](gestures.json)

The first build environment lacked the installed Rust linker on its command path. Adding the local tools resolved that before inference. The first summary writer then rejected a NumPy Boolean. The corrected Boolean export read the same sealed replies and reproduced both output files byte for byte. Their SHA-256 digests begin `51871d1a` and `ca3d163b`. No browser question was regenerated for the numerical comparison.

[Public HTTPS check](online.json) verified the deployed files and repeated all fourteen interactions offline after loading, with identical source images, selections, links and returned drawings.
