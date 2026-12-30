# Checking the local list reader

An English or Chinese answer can contain several separate quotations. The [fitted list reader](../reading-lists/) can favour recovery of individual parts or the probability of the complete answer. On a single CPU core it reproduced **both** sets of recorded GPU answers in 361 of 384 requests. It misses the [release rule](protocol.md) of at least 99% agreement on each view for each decision. Keep this CPU path experimental.

| Input | Parts | Mode | Both | Median CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Clean print | 121 | 123 | 118 | 2.55 |
| JPEG | 122 | 123 | 118 | 2.71 |
| Typed | 126 | 126 | 125 | 0.38 |

Each row has 128 requests from the same four collections. Agreement requires the same list of source intervals, original packets and answer packets. For the 27 changed decisions across both rules, 17 changed the length of the list. Of the remaining ten, five changed positions and five changed original crop bytes at the same positions. The three typed cases that changed had no unusual whitespace to normalise. The set scorer uses bfloat16 autocast on CUDA and ordinary precision on CPU. The comparison includes both the device and execution settings, so it cannot identify a single cause. Agreement alone says nothing about a quotation being the right answer.

All 384 calls completed. Every one of the 961 selected intervals counted once per call was checked against the page and the returned picture. The two rules returned different list sizes in 47 clean, 51 JPEG and 47 typed cases. On each collection's first clean request, the standalone command reproduced the in-process CPU result. It took 8.00 to 11.69 seconds per fresh process. Each collection's first typed case could be re-entered as marks and as native symbols. The [run](result.json) took 938.9 seconds with a peak of 3.44 GiB inside the control group and no swap.

The [offline check](browser.json) opened the four saved reports at desktop and phone widths. The user could switch between lists and return to the original one without starting a reader. The first clean English basic example changed from seven items to four. The first Chinese Zhidao example changed from seven to one. Individual examples and their answer files remain local.
