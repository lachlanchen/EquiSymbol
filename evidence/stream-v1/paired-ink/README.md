# A drawing and its caption in either order

On 64 further book scans, the reader returned the right answer **in both orders on 326 of 512 pairs**. Moving the caption stream one place down the column left 21. The difference was 59.6 percentage points (95% page bootstrap interval 54.9 to 63.9). The compact drawing reader completed 22 pairs. It could receive credit for a resolved empty answer. The new reader lost accuracy when asked for a drawing alone, so it remains experimental.

[Selection and decision](protocol.md) · [Method](method.md) · [Order probability](order.md) · [New pages](sources.json) · [Review](review.json) · [Weight check](fit.json) · [Output record](freeze.json) · [Scores](result.json)

## The paired test

Each page has a vertical column of historical forms. Reversing a question should exchange the two parts of the answer while keeping the addressed entry fixed. Both halves must be correct and stop. The reader sees anonymous glyphs with known character boundaries in the question. It must find the entries and their captions on the scan. For a caption image we require the original from the selected address. For a transcription we check the spelling read from the emitted glyphs. A missing form calls for an empty response. A failed camera receives no credit. Page labels were checked by model review without independent human certification. Source pages and individual judgments remain private.

| Question group | Both orders right | Shifted caption |
| --- | ---: | ---: |
| Second edition | 166/256 | 9/256 |
| Supplement | 160/256 | 12/256 |
| Return the printed label | 184/256 | 14/256 |
| Write out the label | 142/256 | 7/256 |
| English | 197/256 | 13/256 |
| Chinese | 129/256 | 8/256 |
| Named form | 142/256 | 21/256 |
| Position in the column | 184/256 | 0/256 |

Each pair of rows partitions the same 512 trials. For 471 requests where the form exists, the result was 305 complete pairs and zero after the shift. For 41 absences both scored 21. In a separate test, changing only the relation between the two terms (“before” or “after”) reversed the response plan on all 256 pairs. The physical answers were both right on 231.

## Where it failed

The camera returned 421 drawings for 435 reference entries. All 421 matched unique entries. It read 412 of the associated labels correctly. The first example in the browser shows the cost of requiring a transcription. The camera found the shapes of 甲骨文, left the reading unresolved and withheld the entire reply.

On 384 drawing requests the compact reader answered 333 correctly and the paired model 308. The difference of −6.5 points (95% interval −8.6 to −4.4) missed the −5 lower limit. Of 26 losses, 18 Chinese requests switched from a name to a position, and eight English requests switched from drawing to caption. One answer improved. On the earlier 64 pages the change was 326 to 303. The [recount](retention.json) uses the original frozen answers.

## Running the experiment

From the repository root, use an upright scan with the same column layout.

```bash
python -m equisymbol.excerpt_desk --result c4947f46b4e0439a4293fb066a2185e9d6afadfd8d4d3250468d78eda41d3099 --experimental answer SCAN.png --question 'For the first entry, show the actual drawing and then type out the Chinese heading.' --out DIR
```

The three learned components have 365,796 parameters, including the 127,983 new ones. The new network trained for 3,840 updates on 49,152 exercises in 24.6 seconds on one RTX 4090 D. The [first restore attempt](restore.md) exceeded the numerical tolerance. The repeated run passed on full-precision evaluation with a largest difference of 0.0000334. Both used the original training precision.

The [browser test](browser.json) made 138 submissions, including 60 current and 16 earlier recorded requests. It checked the 72 available packets and the recorded refusals. Entering two questions as text, native tokens and saved glyph streams gave identical results within each question. Re-photographing the questions changed the input pixels and packet bytes but preserved both decisions. These are the same examples used to check the interface. Browser median wall time was 261 ms. A warm answer on an already opened page took a median of 8.6 ms inside the reader. Neither time measures general conversation.
