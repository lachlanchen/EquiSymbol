# Checking the reader that actually answered

![The companion reads a Chinese notice in the browser](000001/desktop.png)

Run `ilm-view --auto --serve` on the workstation to enable the learned reader choice. Open [the local page](http://127.0.0.1:8269/) while the command is running. Read the model name with each answer. If the answer comes from the companion, check it in the picture. The companion provides no source coordinates.

The [desktop example](000001/desktop.png) shows a question about the start time. The [phone example](000010/phone.png) asks how many trials a report covered. The latter reader can select the original marks and return their predicted spelling as a separate stream.

We replayed 21 illustrated questions in the installed command and the browser. The nine questions about Chinese notices and an article went to Qwen3-VL-2B. All nine stopped with an exact answer. All twelve English cropped report questions went to Lines. It got ten right, including the phone example. The twelve text submissions to the command went straight to Lines. The same two answers were wrong. These are previously measured examples.

All 42 browser returns across the two window sizes matched the selected reader, answer, stopping status, glyph packets and available source locations from the batch run. Thirty-five full records were identical. The preserved scores allow inspection of numerical differences. The CLI process took 17.23 seconds for 33 requests, including startup and exports. The separate browser process was ready in 11.16 seconds. Both exited.

[Checks and timings](../automatic.json) · [Design](../automatic.md) · [Separate evaluation on 392 other pages](../../unread-print/)
