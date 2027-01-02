# Trace an answer back to a place on the page

[Launch instructions](../../../docs/read-write.md) · [Verification plan](protocol.md) · [Measured replay](browser.json) · [CLI](cli/replay.json) · [Reading weights](../answer-runs/) · [Writing inventory](../full-script/) · [Column rule](../column-reading/)

The reader keeps the picture, its proposed reading and the answer separate. The coloured boxes come from the places where the camera cut the marks. When the writer gives a quotation, the display follows its surviving intervals back through those cuts. A visible match shows where to check a claim. The model can choose an irrelevant field, miss a fact or misread a cell.

[![A two-column programme and the marked source of a reply](examples/desktop-columns.png)](examples/desktop-columns.png)

In the pictured programme the Friday tour starts at the north gate. The workstation reader answered **north gate** in cells 143–152, counting from zero. The morning programme is in the other column. The software marks the proposed reading order and highlights the source of the answer. Both screen sizes returned the same answer and reopened it.

See the [picture](examples/columns.png), [quotation on the page](examples/desktop-columns-map.png), [original marks](examples/desktop-columns-citation.png), [written reply](examples/desktop-columns-answer.png) and [decision record](examples/desktop-columns.json). Save the [page](examples/desktop-columns-source.eqr), [question](examples/desktop-columns-question.eqr), [quotation](examples/desktop-columns-citation.eqr) or [reply](examples/desktop-columns.eqr) to use as a new input. The [narrow display](examples/phone-columns.png) shows the same steps. These are two authored examples for inspecting the software.

## Do the displayed boxes still contain the source pixels?

The camera compares each physical cell to a rectangle of the upright, white-backed original. A separator the layout pass adds between regions has no original rectangle. Failed checks suppress the overlay. The source strip still accompanies a reported quotation. Stepping to a later match changes the highlight. The downloaded quotation keeps the first match. The preview may be reduced to fit 1,800 pixels along its longer side.

We replayed four examples in each of 15 earlier groups and the first two paired library listings in both languages. Each listing contains five questions, each asked under both layouts. The same request can occur twice. Cases include refusals. The comparison checks inputs, outputs and stops against saved inference. A perfectly reproduced quotation can still answer the question incorrectly.

| Selection | Calls | Matched | Extended | With map | Partitioned | Original cells | Highlighted | Extra matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier | 60 | 60 | 16 | 60 | 0 | 22338 | 497 | 6 |
| Directory | 40 | 40 | 30 | 40 | 10 | 5275 | 565 | 0 |
| All | 100 | 100 | 46 | 100 | 10 | 27613 | 1062 | 6 |

Extended counts requests that actually needed the additional alphabet. The count of original cells includes repeated uses. Highlighted counts original cells across all the cited intervals. The camera’s located strips are compared at full size, and a second check compares the displayed picture against an independent resize. On the repeated example, the reader proposed **front desk**. The [wide view](examples/desktop-repeated.png), [phone view](examples/phone-repeated.png) and [intervals](examples/desktop-repeated.json) show why the same words can point to more than one place.

## Run and reuse

The [first command](cli/first.json) produced the same 10-cell answer, page, question, citation, and places as the interactive view. A [second process](cli/second.json) reopened the answer as input without changing either glyph layer or any packet byte. The [refusal](cli/declined.json) returned status `declined` and wrote no answer. A malformed list of IDs returned exit code 2 and created no output directory. The previous launcher remains available as `ilm-read-write-original` on the training workstation.

Both the 1,430-pixel desktop view and the 390-pixel phone layout exercised 24 earlier interactions in addition to the two new examples, including invalid requests, task switching and reuse. The browser made no requests outside the loopback server. The browser check, including startup, took 274.1 seconds. Restore took 36.7 seconds. Peak allocated memory on one RTX 4090 D was 9.59 GiB. The whole-board counter advanced by 0.0069 kWh.

The initial browser comparison treated the application’s repacked citation as the file stored by the inference job, and stopped on a digest difference. Reopening can change compression of the original cells. We compared writer packets to the archived writer bytes and then decoded the browser citation and packed it with the original encoder. The browser produced different file bytes for 43 of the 60 earlier cases. Every repacked citation recovered the exact saved digest. All answer bytes, action sequences, locations and stops matched for these 60 cases. The 40 directory comparisons used browser output files on both sides. This correction affected the verification, with no change to the model or its output.
