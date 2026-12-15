# Two addresses preserve the mark

[Try a passage](https://lachlan.lazying.art/EquiSymbol/forms.html?mode=page&lang=en) · [中文](https://lachlan.lazying.art/EquiSymbol/forms.html?mode=page) · [Protocol](protocol.md)

When a passage cites an unfamiliar sign, its transcription may be the least reliable part of the answer. The first reader sends the location of a span back to the original page. The next reader works directly on the selected cells, including any without names. It returns the index of a mark inside that span and an order for the pictures. This composition preserves the two source locations, the exact colours and any transparency. It adds no trained weights. The two selectors, camera and column model together have 900,044 learned parameters. The dictionaries, drawings, optical index and printing tables are additional state.

![An unnamed shape carried through the passage reader](unencoded.png)

## What travels

For every one of the 903 current [MLQA pages](../../../../page-encoder/glance/fresh.json), a browser without network access reconstructed both packets and returned the same pixels as separate calls. Replacing metadata with unrelated labels changed zero results. All 32 selected anonymous sheets survived a second trip through the reader. The [first selector](../../../../page-encoder/glance/) matched the prior CPU addresses and output ink on all 903.

| Language | Questions | Earlier exact passage answers | Median span time | Median through second reader |
|---|---:|---:|---:|---:|
| English | 374 | 109 | 24.4 ms | 30.45 ms |
| Chinese | 529 | 14 | 10.2 ms | 17.3 ms |

These are reused passage scores. None of these selections opened an exact heading in the atlas. A successful transport can still carry an incorrect answer. In the [Chinese interface check](ink.png) the first reader selected all 18 cells. In the [English check](narrow.png), the question names Tom and the model picked Lee's clause. The second reader has been trained on requests about characters. Its selection within arbitrary prose is exploratory.

## Reproduction

[Browser checks](result.json) · [Timing and agreement for each row](rows.jsonl.gz) · [Verifier](../../../../../../research/check_passage_relay.py)

The first run indexed a dense CPU ledger by the original source index and stopped at a missing key. The source contains gaps for the reserved extension. The verifier now pairs the current inputs in order with their CPU ordinals, checks lengths before inference, and retains both indices. No reserved question, additional model or change to the delivered page entered this repair.
