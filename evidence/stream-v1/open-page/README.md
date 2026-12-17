# Read a page once, ask another question

[Representation and decision](protocol.md) · [GPU measurements](result.json) · [Single-request cost](../alphabet-attention/) · [Code](../../../equisymbol/open_page.py)

What should a reader remember while the document stays open? We kept each measured visual vector, its normalization, the average language feature, a proposed reading and a link back to the ink. A subsequent question can ask for a completely different set of shapes. The model recomputes their probabilities, searches for repeated runs and reads the whole page in the light of the new question.

The test covered 512 pages, each printed twice, with two questions asked in both orders. All 4,096 replies using the open page reproduced the independently requested interval, original ink, proposed glyphs, spelling and selection probability. All 768 additional timed responses from an open page also agreed. These checks concern consistency. A consistent answer can be wrong.

## Cost on one RTX 4090 D

Each print condition contributed 64 pages per pass. The three passes alternated the order of the two systems. Each pair began from encoded bytes. The first open-page request paid the full cost of opening. Neither system retained previous questions or answers. Times include spelling.

| Print | Two separate reads, ms | Open and ask twice, ms | Opening alone, ms | Second turn, ms | Ratio of pair medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 10.17 | 7.06 | 3.26 | 1.80 | 1.44 |
| JPEG | 10.66 | 6.71 | 3.23 | 1.70 | 1.59 |

The first two columns of times are medians of 192 complete pairs per condition. The next two are separate component medians. A new image requires a new measurement. The reduction applies to follow-up questions on one document only.

The median page contained 428 positions. Its arrays used 447,260 feature bytes and 10,272 alignment bytes. The original image took another 380,208 bytes at the median. The general cost for this implementation is 1,045 + 24 bytes per position plus the page. This excludes shared weights, scratch storage and object overhead. Model and kernel setup took 5.68 seconds. Peak allocated GPU memory was 246,792,192 bytes.

[ReadOnce Transformers](https://aclanthology.org/2021.acl-long.554/) studied reusable representations of documents. Here the reusable state answers questions about optical probabilities before any transcription is fixed. A linear projection preserving all possible such queries must preserve the log odds against a fixed class. For the 28,534 fitted keys, a 256-by-256 minor of key differences after exact integer scaling had determinant 41,719 modulo 65,521. These differences span the full measurement space. This restriction on linear projections says nothing about the smallest state sufficient for the final answer alone.

## Interface

With the visual release installed, the following opens a photograph for two typed questions. A question can also be an unlabelled glyph stream. The model chooses the answer before spelling. The `evidence` field keeps the original forms even if a mark has no known spelling.

```python
from pathlib import Path
from equisymbol.visual_language import VisualLanguage
from equisymbol.alphabet_attention import AlphabetReader
from equisymbol.open_page import open_page

model = VisualLanguage.pretrained(device="cuda", camera="joint")
reader = AlphabetReader(model, capture=True)
page = open_page(reader, Path("page.png").read_bytes())
for question in ("Who arrived first?", "Who left last?"):
    answer = page.ask(question)
    print(answer.spelling().text, answer.boxes)
    ink, visible_answer = answer.evidence, answer.visual
```

This example uses the installed reader. The timed comparison used the [Interaction continuation](../reading-transfer/) with the same Joint camera, loaded by [the measurement program](../../../research/open_page/compare.py). It accepts horizontal print and requires at most 960 combined positions. Each instance serves one request at a time.


## Repeated marks on CPU

The first CPU check stopped on a training page with inconsistent visual probabilities. A repeated mark in the question can occupy two different rows of a floating point matrix multiplication. The two rows occasionally produce slightly different approximations to the same probability. Since each occurrence refers to the same event, treating the answers as independent could yield an inconsistent match.

[CpuReader](../../../equisymbol/cpu_evidence.py) evaluates one row for each distinct class and copies its result to all occurrences. The denominator already counts each class once. Marks outside the registered alphabet retain their own picture and have no match in that table.

The [completed check](cpu.json) compared both methods on 32 training questions, each printed twice. The older calculation gave inconsistent values in 262 duplicate rows on 48 requests. All 48 were rejected by the match calculation. Grouping removed the inconsistencies on all 64 requests. The largest difference against dense probabilities over 2,987,372 coordinates was 0.000084. Every retained-page answer agreed with a separate read by the grouped method, including the chosen interval and source ink. Returning part of that ink as a new input also worked in all 64 cases.

The full CPU check took 688 seconds on one core, including the independent dense calculations. It measures numerical consistency on training images. It supplies no CPU latency or accuracy claim on new documents.

```python
from equisymbol.cpu_evidence import CpuReader

cpu_model = VisualLanguage.pretrained(device="cpu", camera="joint")
opened = CpuReader(cpu_model).open(Path("page.png").read_bytes())
answer = opened.ask("Who signed the letter?")
```
