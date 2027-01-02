# A writer that runs in the browser

[Registered comparison](protocol.md) · [Writer implementation](../../../equisymbol/portable_writer/) · [Reproduction](../../../research/portable_writer/) · [Source reader](../coherent-reading/) · [Original weights](../ink-translation/)

The browser can read English print, write a new strip of Chinese glyphs and use those glyphs to answer another question without contacting a server. **The translation is experimental.** With 0.200 mean chrF2 on typeset English, it missed the 0.25 requirement. The full application remains local. The [published reading room](https://lachlan.lazying.art/EquiSymbol/read-page.html) continues to quote the original print.

## What a user can do

The [authored print](examples/desktop-note.png) says the library closes at six on Sunday. The writer produced a [20-glyph strip](examples/desktop-written.eqr). Asked 图书馆星期天几点关门？ the reader selected [6点](examples/desktop-quotation.eqr) from it. Reopening the input, feeding single marks, typing and supplying tokens all reproduced the written pixels. A direct change to the reading layer preserved the original. The browser can also return an unknown shape intact. This example tests the interface. An incorrect translation can supply an incorrect fact to the next reader.

[Full result](examples/desktop-result.png) · [Follow-up question](examples/desktop-question.png) · [Narrow screen](examples/phone-question.png)

The [offline page](site.json) embeds 52,359,239 bytes of reading assets and 68,618,514 bytes of writing assets. The all-in-one file occupies 168,470,449 bytes after packaging. Desktop and mobile-sized Chromium sessions on the workstation took 3.50 and 2.81 seconds to become ready. Both ran the same eight original cases in addition to the interface examples. No external requests occurred. A narrow viewport on a workstation does not measure a phone processor.

## What changed

The CPU writer stores signed eight-bit weights and a binary32 scale for each block of at most 128 entries. Activations are bounded signed integers with magnitude at most 8,191 for the integer products. A [Lean check](kernel.json) covers the arithmetic conditions. The architecture and number of learned coefficients are unchanged. On the 460 [calibration steps](calibration.json) the winning address differed eight times from full precision and once from the separate numerical implementation of the compressed path. The first calibration launch detected a serialization mismatch. Restoring the original field order after reading the sorted manifest reproduced the signed program bytes.

Each pictured request below uses the actual English source. **Original** uses the archived acquisition and full model. **Same** writes at full precision after the new camera. **Browser** writes the same acquired input with the compressed model. The camera chose different runs on six typeset and sixteen screen examples.

| Pictured input | Original | Same | Browser | Browser minus Same (95%) | Browser minus Original (95%) |
|---|---:|---:|---:|---:|---:|
| Typeset, 329 | 0.1997 | 0.1995 | 0.1999 | +0.0003 [−0.0025, 0.0032] | +0.0001 [−0.0027, 0.0030] |
| Screenshot, 43 | 0.1894 | 0.1706 | 0.1766 | +0.0060 [−0.0090, 0.0264] | −0.0129 [−0.0353, 0.0069] |

The score averages per-order character F2 over each segment. Paired limits resample source documents. Both lower limits against the same camera met the prespecified tolerance. The lower limit on screenshots against the original path fell below −0.025. The estimate includes zero. This leaves the cost of switching cameras unresolved. The original writer also missed its delivery criterion.

The browser finished 327/329 and 42/43 replies naturally. It kept 38/57 complete digit sequences in the first group. Acquiring the page and writing the result took a median 289 ms on typeset requests and 221 ms on the separately localized screenshot regions on one CPU core. These times exclude startup. No board energy was measured. The new and full writers agreed on 233 and 26 complete paths at the same input. Similar average scores allow many individual answers to change.

The [physical replay](verification.json) authenticated 1,200 packets. The [recount](audit.json) covered 3,720 scores and 52 intervals. See the [full comparison](score.json) for the additional original-camera arm, source exchange and pooled character metric, and the [browser record](browser.json) for the retained examples. No source documents, trained parameters or translated benchmark answers are included in this release.
