# Ask about a page and reuse one mark

[Install the reader](../../../READING.md) · [Eight questions](protocol.md) · [Original public responses](public.json) · [Adapted responses](page.json) · [Large scans](resolution-result.md)

Type a question, paste text as a page or use an existing image. A page is optional. The answer contains the writer's decisions and a second stream of visible marks, both saved without requiring a transcription.

[![The actual question, short answer and first step on the page](examples/page/page.png)](examples/page/page.png)

The highlighted patch for the first step falls near “gate”. The mechanism reports the cell with the largest weight in one attention layer. It cannot establish which words caused an answer.

## Try the small checkout

The reader uses [362 tracked files](../../../reader-files.txt) totalling **37,008,729 bytes** at the checked revision below, plus the **4,266,647,442-byte** [pretrained backend](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), system fonts and Python dependencies. The initial Git transfer can also include history and metadata. If you already have the repository, use its [installation instructions](../../../READING.md).

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-reader
cd visual-reader
rev=597d9215834556ee7a68e36eaf1653f613d2593a
git show "$rev:reader-files.txt" | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
```

Install the fonts and requirements listed in `READING.md`, then set up the backbone once. If it is already available, replace `--download` with `--folder /path/to/snapshot`.

```bash
python -m equisymbol.setup_reader --download
python -m equisymbol.setup_reader --check
python -m equisymbol.reading --device 0 --model page --replay
```

Open [the local reader](http://127.0.0.1:8193/) while the command is running. On CPU, use `python -m equisymbol.reading --device cpu`. The unqualified model is the public reader. The [saved CPU reply](cpu/answer.png) to “Translate into Chinese. Answer with the translation alone. The bridge opens at noon.” was “大桥中午开放。” without an uploaded file.

A separate [Git checkout](checkout.json) reproduced every file hash using local shared objects. In a [clean installation](standalone.json), the first English and first Chinese typed examples reproduced the development answers, decision streams, question marks, page images and attention maps. Opening and answering in a fresh process on one RTX 4090 D took 11.23 and 11.31 seconds, respectively. These are cold calls. The measurements exclude downloading the model.

## Four notices and two ways to read each question

Two notices exchange the gate assignments and two exchange the duty locations. Both routes display the page to the reader. In the first route it can read the spelling of the typed question. In the second it must read an image of those same letters.

| Reference | Page update, typed | Page update, pictured | Public reader, typed | Public reader, pictured |
| --- | --- | --- | --- | --- |
| 37 | [gate 37](examples/page/0-typed/answer.png) | [37](examples/page/0-pictured/answer.png) | [Limit reached](examples/public/0-typed/answer.png) | [Longer reply](examples/public/0-pictured/answer.png) |
| 12 | [gate 12](examples/page/1-typed/answer.png) | [12](examples/page/1-pictured/answer.png) | [Longer reply](examples/public/1-typed/answer.png) | [Longer reply](examples/public/1-pictured/answer.png) |
| 东门 | [东门](examples/page/2-typed/answer.png) | [东门](examples/page/2-pictured/answer.png) | [Longer reply](examples/public/2-typed/answer.png) | [Longer reply](examples/public/2-pictured/answer.png) |
| 南门 | [周二在南门。](examples/page/3-typed/answer.png) | [南门](examples/page/3-pictured/answer.png) | [Longer reply](examples/public/3-typed/answer.png) | [Longer reply](examples/public/3-pictured/answer.png) |

Exact short replies scored 1/4 typed and 4/4 pictured with the page update, compared with 0/4 each for the public reader. All eight updated replies and the seven completed public replies identified the expected place. One public reply reached the limit of 64 decisions. These are authored interface checks. They show the difference between concision and information. The [larger study](../asked-to-copy/) includes additional articles, paired questions and a page substitution control.

## Reuse and its limits

On the first notice, native IDs, Qwen IDs and the saved anonymous glyph packet reproduced the typed response, including the earlier writing steps and feedback. In a new exchange we inserted a travel note in a question, then picked that image from the question stream and inserted it into a second question. The original image and the [reused mark](examples/page/after/question.png) gave the same response under the new question. The [visible answer](examples/page/after/answer.png) still contained an explanation despite the request for a city alone. Picking the first glyph in “gate 37” preserved the mark, but the [result](examples/page/letter/answer.png) asked for clarification.

[![The travel note selected as a single item in the question](examples/page/question-select.png)](examples/page/question-select.png)

### Implementation checks

A Python tuple becomes an array in JSON. We compare the full serialized fields. An early browser check stopped at a hidden settings control. A second [comparison](first.json) found that processing the page before the question kept every output file and feedback ID but changed a single tie from one to two alternatives at decision 18. The browser now reads the first page and question together, then caches the completed turn. The final runs retained the full comparison, including tie counts. Both editions passed all five browser actions. The distribution check also verifies that the transient GPU lock is empty and released before comparing the checkout to the manifest.

[Reproduce the interface test](../../../research/reader_access/verify.py) · [Standalone installation](../../../research/reader_access/distribute.py) · [Sparse Git test](../../../research/reader_access/checkout.py)
