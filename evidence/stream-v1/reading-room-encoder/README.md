# Searching nine books while the visual writer is open

A question can arrive as a picture. In this test the application searched 5,657 scanned and rendered pages, selected one page and answered on the same RTX 4090 D. The picture route took a median 3.40 seconds from query to written answer after startup. The writer saw the selected page, including the mistakes of the search engine.

```sh
tools/ilm --library --semantic
# Or supply a trusted local book
tools/ilm --pdf /path/to/book.pdf --semantic
```

Open the address printed in the terminal. Select a book or **Search all books**. **Read a page** gives one short answer from the entire selected page. **Read selected regions** lets the native reader choose which parts to show. Expand the inspection panel to see the image given to the writer. **Visual chat** keeps the page for follow-up questions. An explicit page number bypasses search. A PDF attached in the form uses the native optical search. The optional second encoder serves the books opened at launch.

## Two routes to the same writer

The compact visual reader has 81,932,350 parameters. The companion has 8,825,987,777, including its pretrained Qwen3-VL-8B-Instruct backbone. The [page encoder](../reading-shelf/) adds 2,127,532,032 pretrained parameters. Its weights stay in host memory between calls. A query borrows 4,255,064,384 bytes of device weight storage for one evaluation. The writer and the native reader stay on the card.

For a picture, the page encoder compares image features. For typed text the application also reads a rendered copy with the native model and combines ranks with the text-to-image search. The writer receives pictures in both cases. The native search alone remains available by omitting `--semantic`. Loading the extra encoder requires the [pinned private checkpoint](../../../equisymbol/document_eye/loan.py). A new book needs a first pass through every page. Keep the generated directories private. They hold page features only.

| Warm measurement | Pictured input | Typed input |
|---|---:|---:|
| Median search, 18 requests | 1.682 s | 2.251 s |
| 95th percentile search | 2.791 s | 2.809 s |
| Median staging time within search | 1.012 s | 1.023 s |
| Median through writing, 9 requests | 3.399 s | 4.043 s |
| 95th percentile through writing | 4.844 s | 5.076 s |

The regular conversation route also completed nine first turns at a median of 4.916 seconds. Startup took 74.61 seconds to open the writer and native reader, 1.20 seconds for their library and 7.80 seconds for the extra encoder with its page directories, separately measured. Peak tensor allocation during questions was 20.91 GiB. The full run reached 21.23 GiB including an additional indexing test. Host cgroup memory peaked at 12.59 GiB, with one CPU core and zero swap. The whole board counter advanced 28.53 kJ through indexing and inference. The counter includes other board activity.

## What the comparison establishes

The [protocol](protocol.md) selected two questions per volume. Every query was encoded again. All 203,652 page scores, all 36 full orders, tie counts and selected page digests matched the earlier staged run. For the first question per volume, both input formats reproduced all 18 earlier wide replies including stop, glyphs and decoded text. These are consistency checks on familiar questions. Incorrect answers can recur exactly. [Independent search and answer results](../reading-shelf/) quantify that risk.

The nine [page directories](index.json) take 46,524,140 bytes. A first export stopped on a path conversion after writing a directory. The corrected exporter checked the surviving bytes on restart and validated all original page identities. The [live run](trial.json) also built a 16-page directory from a local paper in 26 seconds, reopened it and rejected a changed PDF digest and a damaged directory. The [independent comparison](result.json) records full rank checks and timing. The three executables are [prepare](../../../research/reading_room_encoder/prepare.py), [trial](../../../research/reading_room_encoder/trial.py) and [compare](../../../research/reading_room_encoder/compare.py). Private volumes and model weights are required for a full replay.
