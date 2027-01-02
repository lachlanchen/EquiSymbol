# A page question while the GPU is busy

[Interface](../../../docs/illustrated.md) · [Delivery conditions](protocol.md) · [Held lease](cpu.json) · [Free GPU](writer.json) · [Launcher](../../../tools/ready_studio/) · [Checks](../../../research/ready_studio/)

Glyph Studio can read an ordinary printed passage before it loads the 4B model. **Quick quote** runs the same small reader as the [browser edition](../coherent-reading/) on the CPU. It always proposes an interval, including on a page without the answer. A single click on the large model's button requests that model and never substitutes a quick quotation. A refusal leaves the current inputs available.

## On the workstation

With the project GPU lease held, the server announced a local address after 1.43 s. The complete first trial, including launching Chromium, requesting a quotation, checking a blocked 4B request, repeating the quotation, downloading the result and reading its marks back, took 6.08 s. The process closed without initializing CUDA. The available-GPU run opened after 1.29 s. The earlier [eager launch](../illustrated-port/launch.json) took 39.3 s to offer the complete model. Here the first explicit 4B question took 39.03 s including loading. Moving work to the first request helps a reader who only needs the CPU. These individual clocks do not compare steady-state model speed.

| Input | Quick quote | Original marks | Time to response |
|---|---|---|---:|
| [Indoor pool](en.png) | 30 July | 69–75 | 1.56 s |
| [北站接驳车](zh.png) | 每天上午八点 | 22–27 | 0.21 s |

The two authored examples check operation. In both views the writer was also asked to run with the lease held. It reported the conflict, the same quick request succeeded again, and the downloaded two-layer packet reopened unchanged.

## Do earlier results transfer?

Each of 24 [museum screenshots](../museum-screens/) had two questions. We issued each again on a different screenshot. 96 of 96 spans and 96 proposed readings matched the earlier CPU output. Both planes matched exactly for 96 answers. 96 also matched as compressed EQR files. Each proposal was compared directly with its own source region. The median request including local transfer took 0.93 s. The support check flagged 4 of 48 original prompts and 37 of 48 exchanged prompts. Support is a model score. Neither agreement with the previous response nor high support implies a correct answer.

The second process served the two CPU examples, an ordinary question, a worked calculation and a translation. It read back the calculation and translation, repeated the page question, then returned to the same quick quotation. After that it found an inline drawing on each of two gate notices, in English and Chinese. Both original crops survived download and reuse. These are repeated demonstrations. Only the presentation and the time of loading changed.

After installation, the menu resolved to the checked program. From a different working directory the ordinary command read a [saved source](../phrase-ink/examples/desktop-source.eqr) unchanged. An early help check closed its output pipe after six lines. Writing the complete help to disk succeeded. [Activation and command check](installation.json)

The visible browser page made 45 observed local requests across the two processes. No external requests from those pages were seen. The test also exercised local calls through the request client, including the 96 museum trials. The clients closed both listeners. The parent cost records describe the harness. The separate workstation launchers use one CPU, a 14 GiB host limit, no swap and an allocator limit of 16 GiB on one GPU when loaded.

## Reproduction

Keep the separate [installed edition](../illustrated-port/) intact. From the prepared project run the CPU check with the GPU lease held or available. The writer check requires a free GPU. Both run the actual application from the home directory. After checking both receipts, use the verified SHA-256 of the writer receipt to activate the menu. Add `--restore` to return to the previous eager launcher.

```sh
python -m tools.studio_on_demand 9ba7cfba1c4eb11a29130bb375ce7fd6907154accea1a20b0d4849dd4ef6d678
```
