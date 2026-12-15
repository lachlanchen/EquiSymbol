# Asking several questions of one page

A reader can measure a repeated glyph once and still answer each question separately. The [381,666-parameter Effect reader](../../../) first reduces the visual input to 32 numbers per glyph. This layer has no access to neighbours, position or question. Index it by the complete visual key and keep a separate address at every occurrence. A new question still changes the overlap features, interactions and span scores. Two erased questions of equal length give the same hidden field under a shared window plan, so that field can also be reused.

## Reading and inspecting the page

From the checkout with a C++ compiler and the CPU dependencies installed, run

```python
from equisymbol import ILM
from radial.ilm.shared import Reader, Page

model = ILM(reader=Reader.bundled("effect"))
page = Page(model, "A blue ferry left the pier before dawn.")
questions = ["What left the pier?", "When did it leave?"]
answers = [page.read(q) for q in questions]
assert all(a.copy.apply(page.tape).visual == a.visual for a in answers)
field = page.fields(questions)
print(field.whole.shape, field.erased.shape)
```

Each array here has shape (2, 39, 64). The page can also come from a token projection, a picture imported into the model or an unnamed glyph stream. Editing with `page.replace(i, glyph)` creates a new page. The old answer address cannot be used on the edit. Each answer uses its own window plan. For spatial comparisons across questions, `fields` instead covers every question with the same windows, chosen using the longest question. Its arrays contain the whole and question-erased representations before the answer head. They are observations for training or inspection. They do not expose derivatives through the C++ code. `field.grid("effect")` supplies their difference to the [interaction objective](../) in PyTorch. Ordinary reading and field extraction require no PyTorch import.

## Results on one processor core

The first four eligible training paragraphs per language and four questions per paragraph were fixed in the [earlier measurement](../result.json). Entries are milliseconds per set of four questions, using the median of seven alternating measurements for each paragraph and then the median across paragraphs. Inputs were already segmented. The first two columns include both whole and erased fields. The last three measure ordinary intact answers with the native CPU reader.

| Pages | PyTorch fields | C++ fields | Independent reads | Prepare once and read | Already prepared |
|---|---:|---:|---:|---:|---:|
| SQuAD 1.1 | 123.685 | 39.293 | 22.954 | 22.595 | 20.987 |
| CMRC 2018 | 123.709 | 29.819 | 26.161 | 20.393 | 18.320 |

The field speed ratios of 3.15× and 4.15× include the change of implementation. Compared with the earlier native reader, preparing once for four questions saved a median 0.225 ms in English (17 of 28 measurements faster) and 4.419 ms in Chinese (28 of 28). With the page already prepared, ratios were 1.09× and 1.43×. The stored float and index arrays used 8,704–41,436 bytes per page, excluding original ink, keys and Python objects. The 49,928-byte library took 1.075 s to build and load. Restoring the weights took another 4.73 ms. The full verification used 521.4 MiB at peak, including both implementations, with zero swap.

Hidden coordinates differed from PyTorch by at most 0.00000525. Across 8, 16, 32 and 64 regions the largest absolute loss difference was below 0.0000005. Every finite native score agreed on 311,110,122 candidate positions in 7,386 windows of the earlier 3,283 XQuAD and MLQA requests, intact and erased. All 6,566 maxima, addresses, packets and answer images matched, as did the 64 training-page reads with another 4,542,720 scores. This establishes parity on these inputs. Accuracy and generalization remain those of the original reader.

[Protocol](protocol.md) · [All 280 timing observations and parity counters](result.json) · [Implementation](../../../../../../radial/ilm/shared.py) · [Comparison](../../../../../../research/check_ilm_shared.py) · [Independent reduction](../../../../../../research/replay_ilm_shared.py)

```sh
python -m research.replay_ilm_shared 379f065d30c9023867db8f236904b403848c592a51df7fb68a654d2e384b54ab
```
