# The selected row can be right while the answer gets worse

[Complete openings](../consultation/) · [Comparison](protocol.md) · [Learning rule](method.md) · [Results](result.json) · [Independent recount](recount.json)

The reader consults an illustrated dictionary. A small model predicts where to look from two pictures, the question and each printed heading. It never reads the value to make this decision. We keep the page title and selected rows, in order, and let the same language model answer. A failure to select anything leaves the complete page in view.

**The reader lost 46 previously correct short answers and gained 22. In 43 of the losses it had isolated exactly the right row.** Finding a smaller area to read can remove useful context. It also changes how large the text appears after encoding. This experiment does not separate those effects.

## Short answers on the original pages

On the [previous consultation questions](../consultation/), 128 entries each had two different requests, both typed and pictured. The reader made the same page turns, including 19 incorrect or missing openings. One control selected the rows for the other question from the same entry before giving the writer the original question. A correct answer requires the right page, the complete value after ordinary normalization and a natural stop. An absent answer earns no credit.

| Correct | Complete page | Selected rows | Other question's selection |
|---|---:|---:|---:|
| Typed /256 | 177 | 165 | 77 |
| Pictured /256 | 179 | 167 | 56 |
| Chinese characters /256 | 201 | 206 | 90 |
| English words /256 | 155 | 126 | 43 |
| All observations /512 | 356 | 332 | 133 |
| All four for the entry /128 | 51 | 43 | 2 |

The difference from full pages was −4.69 percentage points (95% interval −8.40 to −0.98). The difference from selecting with the other question was +38.87 points (+33.79 to +43.75). These are paired percentile intervals from 10,000 draws of entries. The selector kept the desired row in 482 of the 493 correct openings. It isolated that row 327 times, of which 217 answers were correct and 110 failed. The 150 unchanged correct openings yielded identical correctness. Visual positions across the 501 available pages fell from 337,239 to 199,073. The previously recorded full answers are a quality control. There is no matched timing comparison for these requests.

## Counting the drawings on other pages

On a separate set of 128 entries previously seen in a [direction task](../illustrated-order/), we asked for the number of illustrated forms of each character. Every entry had one question in English and one in Chinese, with print treatment alternating. The question gave no count. The generator had to write an integer. Moving a selection by one row preserved its size.

| Correct | Full | Selected | Displaced |
|---|---:|---:|---:|
| English /128 | 21 | 66 | 18 |
| Chinese /128 | 14 | 14 | 14 |
| Both /128 | 4 | 4 | 0 |
| Total /256 | 35 | 80 | 32 |

Selection gained 52 answers and lost seven against the whole page (+17.58 points, +12.50 to +22.66). It identified exactly the drawings for 81 English requests, yielding 65 correct answers. **All 128 Chinese requests fell back to the whole page.** Each language used one new question form. A difference between these two phrasings cannot establish a general language difference. Only four entries were counted correctly in both languages. Overall accuracy missed the required majority. Median times per count were 142, 145 and 150 ms, respectively, for preparation, selection and generation. All 768 count answers stopped.

## Cost and decision

Training used 32,768 question pictures from 4,096 separate entries and 62 heading pictures. None of the evaluation families were in that training set. The selector added 1,371,224 parameters, 5,510,816 bytes of weights. The original visual writer stayed fixed. Training took 103.8 seconds on one RTX 4090 D (1.31 GiB peak allocated, 28.0 kJ for the whole board during measurement). Recording 1,770 fresh responses took 307.8 seconds including startup, 4.18 GiB peak allocated and 55.8 kJ for the board. Images, answered streams and the learned state remain local. [Source verification](../../../research/visual_evidence_selection/grade.py) checks the retained pixels and output streams. The [recount](../../../research/visual_evidence_selection/recount.py) uses entry multiplicities and counts changes conditional on the crop.

Neither comparison meets the declared condition for use. The ordinary reader keeps the complete page. Future work should retain access to the original scene while learning which details to enlarge.
