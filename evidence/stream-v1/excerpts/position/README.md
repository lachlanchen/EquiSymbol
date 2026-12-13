# Illustrated replies improve when the evidence comes first

When a reader asks for the origin of a written form and then for the meaning of the same character, can the model change the explanation while keeping the right illustrations? On 320 entries, it answered **both** newly worded requests for 285 entries in English and 253 in Chinese. The same training examples with the quotation placed after the drawings yielded 253 and 235. Putting the quotation first gained 37 and lost 5 English pairs, a net 10.00 percentage points (paired 95% interval 6.25 to 14.06). In Chinese the model gained 26 and lost 8, or 5.63 points (2.19 to 9.06).

The [design](design.md) uses one trained 79,524,480-parameter language model. Two copies of its 1,357,698-parameter editor continued on [matched examples](procedure.md). The headword and its reading still precede the quotation. Each fit took 12,353 updates on one RTX 4090 D, 834 s with the quotation last and 840 s with it first. Both peaked at 4.06 GB of allocated GPU memory. The title search, editor and dictionary all contribute to the scores.

## What a reader receives

A complete pair needs the two different requested facts from the article, its headword and reading, all the original drawings in historical order, and a natural stop. A reply with the competing complete quotation also fails. The single conversational request asks about the form without specifying the reply format. For this row we test the cited explanation of origin and a natural stop. Requiring the full illustrated reply on the quotation-first model gives the same 289 and 283. All counts below include title search.

| Questions, out of 320 | Starting editor | Quotation last | Quotation first |
|---|---:|---:|---:|
| Earlier English pair | 108 | 253 | 249 |
| Earlier Chinese pair | 99 | 268 | 272 |
| New English pair | 7 | 253 | 285 |
| New Chinese pair | 27 | 235 | 253 |
| Conversational English | 216 | 278 | 289 |
| Conversational Chinese | 205 | 277 | 283 |

The [questions](questions.json) changed while the entries stayed the same. On the 81 families absent from the earlier editorial training, the quotation-first model completed 77 new English pairs and 64 Chinese pairs. Giving it the right article for all 320 entries raised the new Chinese score from 253 to 290, but the English score only from 285 to 286. Reversing the supplied pictures and captions left these two totals unchanged. Substituting another article yielded zero complete pairs. This measures selection and faithful quotation in a known collection. The references do not establish historical truth or test free historical reasoning.

## What the editor lost

The [decision rule](design.md) keeps the previous default. On commands to put two specific pictures in opposite orders, with the right page available, the original picture reader completed 249/256 English pairs and 199/256 Chinese pairs. The starting quotation editor completed 145 and 170. The continuations recovered 214 and 197 with late quotations, 226 and 198 with early ones. Both missed the English retention threshold. The early model also fell from 57 to 43 complete pairs on the 64-entry dictionary test. It still retrieved the right title for all 128 requests. Providing the right article again left the 43 pairs unchanged.

The [training check](training-check.json), [late](late-fit.json) and [early](early-fit.json) runs, [sealed outputs](freeze.json), [paired estimates](result.json) and [independent recount](recount.json) cover 46,848 reply records across all three editors. The original texts, page images, individual outputs and checkpoints stay in the local research collection.
