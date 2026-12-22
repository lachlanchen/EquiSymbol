# Two questions, one photograph

[Registration](protocol.md) · [Exact search and proofs](theory.md) · [Scores](result.json) · [Independent recount](recount.json) · [Installation check](service.json)

Which exit letter is shown for Connaught Road Central? Which exit letter is shown for World-Wide House? The small visual reader returns two pieces of the original. Click the pair to download it as a glyph stream.

[![The timestamp selected for the first question](examples/en/separated/1.png) ![A character fragment selected for the second question](examples/en/separated/2.png)](examples/en/separated/both.eqg)

**Both English selections are wrong.** The reader found a time stamp and a fragment of Chinese writing. The requested letters are A and B. Separating two bad selections does not fix them.

```sh
python -m equisymbol.read_separate \
  --page-image evidence/stream-v1/printed-address/sources/station.jpg \
  --first-text 'Which exit letter is shown for Connaught Road Central?' \
  --second-text 'Which exit letter is shown for World-Wide House?' --out two
```

Each question can also be a picture, a sequence of glyphs or native token IDs. Compare the [original positions](examples/en/separated/marked.png) with the [independent choices](examples/en/independent/marked.png). On these two questions and the [Chinese pair](examples/zh/separated/marked.png), the locations already differed, so the extra constraint made no change. The sign is a crop or marked copy of [FAIWOODAS Shaumi's Central MTR photograph, August 2022](../printed-address/examples.md), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It shows a historical directory.

## Does spatial exclusion help?

With the photograph held fixed, we compared choosing regions independently with requiring two regions to have disjoint interiors. We took the first two questions in each qualifying language and photograph group on EST-VQA. The numbers count pairs for which **both** regions met the released overlap threshold.

| Reading | English, 224 pairs | Chinese, 240 pairs | Total out of 464 | Individual hits out of 928 |
| --- | ---: | ---: | ---: | ---: |
| Two pictured questions | 34 → 46 | 56 → 64 | 90 → 110 | 381 → 374 |
| With both written replies | 70 → 83 | 69 → 76 | 139 → 159 | 490 → 495 |

The gain for both hits was 4.3 percentage points for either reading, with pooled paired 95% limits of 1.9 and 6.7 points. The Chinese lower limit was zero in both cases. On the questions alone, more double hits came at the expense of seven individual hits. The original criteria for recommending the restriction to everyone failed. Distinct questions can refer to the same word. The reader therefore exposes both decisions. The second row uses earlier answer images generated with the 8B writer, whose cost is additional. These scores measure the regions alone.

## What ran on CPU

The isolated package had 208 files and 73,371,980 project bytes. After imports, loading took 0.223 s. On one core the median scene pass took 547 ms, followed by 37 ms for two questions or 55 ms with supplied replies. The first attempt to record times stopped at a mismatched key after inference. We [corrected the recorder](https://github.com/lachlanchen/EquiSymbol/commit/4581bddb) and repeated the deployment check. The original study remained unchanged.

All 3,712 selected indices were the same as on the frozen fields. One of the 928 disjoint, question-only crops started a pixel higher, changing its image and one numerical overlap. An [additional recount](cpu-grades.json) recovered the same acceptances and pair outcomes on all 1,856 decisions. Keep both original pixel manifests. The CPU and archived images are not interchangeable on that case.
