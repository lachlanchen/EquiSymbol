# Reopening one picture for several independent questions

[Protocol](protocol.md) · [Checks and timing](result.json) · [Per-question comparisons](comparisons.jsonl.gz) · [Implementation](../../../equisymbol/on_page.py)

Reusing the prepared image cut elapsed time by **14.5%** for 128 requests. All 1,260 outputs and all 9,269 decision maps matched the original single-question run. The comparison includes English and Chinese, typed and pictured questions, and substituted pages. These are repeatability tests on existing inputs. They do not measure correctness on new documents.

| State shared across questions | Identical records | Identical arrays | 128 requests (s) | Through first on each page (s) | Remaining (s) | Board J | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None after scanning | 1,260 | 1,260 | 16.22 | 4.27 | 12.01 | 3,886 | 4.176 |
| Prepared image | 1,260 | 1,260 | 13.86 | 4.16 | 9.72 | 3,646 | 4.176 |
| Image and causal prefix | 1,153 | 0 | 11.49 | 5.10 | 6.34 | 2,492 | 4.207 |

Times and whole-board energy are medians of four passes on one RTX 4090 D. The first 16 pages of each language each had four requests. Every pass charges reopening each prepared page once. Component medians need not add to the total. Resident allocation was 4.000 GiB. The comparison excludes reading the initial pixels into positioned streams. Processing the original images for the wider **210-page** check took 133.02 s for the pages and 45.13 s for the questions. A speedup for a batch of follow-up questions does not imply the same speedup for a photograph submitted once.

Sharing the causal prefix changes the sizes of matrix products. It changed boundary records on 107 questions, feedback on 65, visible answers on 64 and stops on two. Among 8,815 aligned decisions 411 had different maximum locations. The largest absolute array difference was 0.2283. Both methods passed their own 24 reversed-order comparisons. The first edited picture changed the map, and reopening the original restored the original map. No answer is carried from one question to the next.

Use the prepared image when several questions concern one page. The faster prefix computation remains an explicit experimental option.

```python
from equisymbol.reading import open_reader
from equisymbol.on_page import opened

with open_reader(model="page", device="0", replay=True) as reader:
    with opened(reader, page, split=False) as view:
        for q in questions:
            reply = view.read(q, limit=64)
            print(reply.turn.result.answer.record()["text"])
```

Here `page` is a page stream returned by `reader.ingest(image_bytes, page=True)`. A changed page requires a new opening.
