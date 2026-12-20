# What a reader can answer with a book open

[Use the reader](../visual-input/) · [Book collection](../shelf/) · [Questions and decision](protocol.md) · [Selection](selection.md) · [Complete scores](result.json) · [Second count](recount.json)

**The reader found the right entry and returned the requested fact 356 times in 512 questions.** With no book, it gave 35 correct short answers. With the next entry in the collection, 19. Supplying the right page directly gave 371. The same set of questions and the same writing weights were used throughout.

## Both facts from the same entry

We selected 64 illustrated Chinese characters and 64 English entries in further families of the local index. Each entry supported two distinct questions, one asked in Chinese and one in English. We tested the same pair in type and again in another font with simulated damage. The questions request short fields such as a pronunciation or an origin. The wording was constructed. Answers had to match the displayed value after Unicode NFKC normalization, case folding and collapsing whitespace. The model had to stop on its own. Consultation also required opening the right page. An entry with just one correct answer gets no pair credit.

| Collection and request | Alone /64 | Consulted /64 | Given the page /64 | Exchanged /64 | Consultation minus alone, 95% interval |
|---|---:|---:|---:|---:|---:|
| Characters, typed | 1 | 36 | 38 | 0 | +42.2 to +67.2 pp |
| Characters, pictured | 0 | 40 | 42 | 0 | +50.0 to +73.4 pp |
| English, typed | 0 | 31 | 34 | 0 | +35.9 to +60.9 pp |
| English, pictured | 0 | 27 | 30 | 0 | +29.7 to +54.7 pp |

The lower limit also exceeded zero against an exchanged page for all four groups. At least half of the individual answers in each group were correct. The reader met the [planned criterion](protocol.md) for short fields. These are 128 entries observed twice each. Adding the two presentations gives 134 successful entry pairs out of 256 observations. We resampled whole entries within each comparison.

## Where the answers fail

The [heading reader](../verified-heading/) sees the pictured question. It opened the correct entry 493 times, opened another entry eight times and found no title eleven times. Even after correct openings the writer missed 137 answers. Three did not finish and 134 finished with different wording. The correct page alone therefore leaves most of the errors in place.

| Entry type | Correct short answers | All observations |
|---|---:|---:|
| Chinese character | 201 | 256 |
| English affix | 44 | 52 |
| English composition | 44 | 52 |
| English root | 25 | 52 |
| English book entry | 22 | 52 |
| English history | 20 | 48 |

The local collection contains the selected entries by design. The answer writer sees a picture with visible fields and pictures, without a transcription or indication of which row to use. The [reader](../../../equisymbol/visual_dialogue/consult.py) keeps separately attributed source images alongside its answer. All four conditions use the same Qwen3-VL-2B-Instruct backbone and prediction update. Previous exposure of the backbone to public data is unknown.

## An explanation can still be wrong

In the [separate browser demonstration](visits.md) the reader opened nine of eleven requests. Each opening matched its subject. A follow-up about 水 returned the Mandarin pronunciation from the page. In two other replies the writer claimed nine forms for both 火 and 女. There were five drawings of 火 and six of 女, each on a sheet with nine rows. The other rows showed written information. On 木 it named the earliest form without giving the requested comparison. Page retrieval and factual explanation need separate evaluation. These examples have no numerical grade for interpretation.

## Run costs

[Opening the books](openings.json) took 83.3 seconds of measured operation time. [Writing and recording](free.json) took 298.1 seconds. The two intervals used 10.55 and 55.95 kJ on the entire RTX 4090 D board. Peak allocated device memory was 4.49 GB or less. The two model loads took 8.0 and 7.8 seconds separately. Of 2,048 possible replies, 11 had no opening and 493 used the same response on a byte-identical input. The 1,544 actual generations used one request at a time. A second pass reconstructed the answers and all 12 paired intervals. Individual materials remain private.
