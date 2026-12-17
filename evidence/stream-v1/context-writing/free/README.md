# What the writer can answer from a page

[Study design](../protocol.md) · [Page sources](../../visual-reading/) · [Output records](freeze.json) · [Assessment](result.json)

On the original glyphs the writer with contextual input gave **225 of 1,024** correct answers. The addition brought seven more exact answers than its parent. Fifty answers improved and 43 worsened, a difference of 0.68 percentage points (95% interval −1.17 to 2.54). The comparison with the equally trained local projection favoured context by 1.76 points (0.29 to 3.32). The planned claim required positive lower limits in both comparisons. The original writer remains the control.

Each writer answered two questions about each of 512 articles. The model could produce a new reply in visual marks or copy from the page, with no given answer options. Each free reply used at most 48 decisions. We locked all 12,288 replies before scoring. These articles were already used in the earlier [location comparison](../../visual-reading/). Their arrangement here also tests what happens when the whole question is replaced by an equal number of blanks.

Each source column gives normalized exact answers with a natural stop among 256 questions. Both counts articles where both questions were correct. Stops counts responses with an ordinary end out of 1,024.

| Writer | Input | English news | English reviews | Chinese news | Chinese reviews | Exact | Both | Stops |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Guided | original marks | 142 | 52 | 16 | 8 | 218 | 51 | 929 |
| Guided | erased | 0 | 0 | 7 | 3 | 10 | 0 | 447 |
| Guided | clean print | 97 | 32 | 17 | 8 | 154 | 27 | 913 |
| Guided | compressed | 112 | 38 | 15 | 11 | 176 | 29 | 936 |
| Shape | original marks | 136 | 48 | 13 | 10 | 207 | 45 | 936 |
| Shape | erased | 2 | 0 | 8 | 3 | 13 | 0 | 409 |
| Shape | clean print | 101 | 30 | 14 | 9 | 154 | 24 | 931 |
| Shape | compressed | 104 | 40 | 14 | 9 | 167 | 32 | 949 |
| Context | original marks | 141 | 57 | 17 | 10 | 225 | 52 | 946 |
| Context | erased | 1 | 0 | 8 | 3 | 12 | 0 | 412 |
| Context | clean print | 101 | 33 | 18 | 11 | 163 | 27 | 940 |
| Context | compressed | 108 | 41 | 18 | 13 | 180 | 29 | 959 |

Guided is the starting writer. Shape and Context received a further course with one additional 65,536-parameter connection to the same frozen reader. Shape uses the local visual features. Context uses the reader's recurrent representation of the page. With the line camera each continuation has 21,222,362 trained scalars. The [training protocol](../protocol.md) records earlier teacher use. No teacher ran at test time.

Erasing the question reduced Context's score by 20.80 points (18.55 to 23.05). Natural stops fell from 946 to 412. Thus the difference includes a change in how long the model writes. Dropping four documents with earlier pretraining matches left Context at 22.02% exact, averaging the four collections equally. We used 10,000 resamples of whole documents within each collection for the intervals.

The writer still missed 485 of 512 Chinese questions with the original marks. In English news, accuracy fell from 141 to 101 of 256 with clean print. JPEG includes a change of scale. These are controlled page renderings. No improvement on live photographs follows from this experiment.
