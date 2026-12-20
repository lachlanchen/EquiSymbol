# Writing between two drawings in a second edition

[Local interface](interface.md) · [Mixed writer](../inline-glyphs/) · [Public sources](../ancient/chronicle/plates.json)

The private edition gave us an instructive failure. Asked for an oracle-bone form of 地, which was absent from that page, the writer chose another script. To make the evidence inspectable, ask the same six character questions from the [original browser test](../inline-glyphs/local.md) on the [public atlas](../../../docs/forms.html). Keep the same terminal Split model, same heading generator, same question bytes and input formats. The ordinary title generator opens the public book directly. No locator, remapping, conditioning on an expected title, extra inference pass or retry. Keep the first outcome of each request even if the earlier answer was better. Check the downloaded question, page, full stream, row addresses, typed text, stop and re-entry into a user page. Show the first water request and the absent-form case in reporting. This second rendering is an illustration on familiar subjects, separate from any independent transfer cohort.

Run locally with the [same trained updates](../visual-dialogue/reader.json) and the existing 2B model. The additional `--mixed` option opens the edition with the original title reader and experimental interleaved alphabet. It does not require the locator, access to private book images or the private shelf.

```sh
python -m equisymbol.open_inscription serve --mixed --device 0 --port 8193
python -m equisymbol.open_inscription answer '水字最早的甲骨文原图是什么样的？请先给我甲骨文原图，然后写出拼音，最后给我篆文原图。' --mixed --device 0 --out /tmp/two-pictures
```

Use the browser's **Mix type and pictures** option before asking the book. A title which has no entry stays unresolved. A requested stage which the book lacks can lead to an incorrect quotation. Check the linked file addresses for each drawing. The names follow Wikimedia Commons. Unicode License v3 accompanies the Unihan text.

Use one RTX 4090, one CPU, 20 GiB host, 19 GiB allocated device memory, no swap and at most 35 minutes for all six requests and their physical checks.
