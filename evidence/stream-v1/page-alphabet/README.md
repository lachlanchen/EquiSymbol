# A visual alphabet for a single page

[Six browser examples](browser/) · [Design](protocol.md) · [Geometry and proof](theory.md) · [Training](training.md) · [Paired results](result.json) · [Recount](recount.json)

A writer can quote an original drawing in the same sequence as ordinary letters. When its next action selects a numbered drawing, the reader receives the selected pixels before making the next choice. That allows a glyph outside the typeface to appear between typed words and to become part of a later question.

These are the two complete replies to requests about 山 in opposite orders. The [interactive check](browser/) also shows a wrong period for 日 and a follow-up turn using just the emitted drawings.

[![First the oracle-bone form, then the bronze one](browser/oracle/answer.png)](browser/oracle/view.png) [![Bronze, then oracle bone](browser/bronze/answer.png)](browser/bronze/view.png)

## How much did it help?

**Page** uses the features of each visible reference row as well as the printed number next to it. **Index** uses the numbers. Both fit 6,590,465 parameters on the same 12,288 pictured requests using the same frozen Qwen3-VL-8B-Instruct base. Both have the same number of alternatives and the same distance between every pair in the address space. The comparison changes how the model writes an address and how it reads that choice back. The [mass-preserving switch](../../../equisymbol/visual_dialogue/page_alphabet.py) also leaves ordinary digits available as text.

A character question asks for two original drawings with a typed field between them. The second request reverses the drawings. For English words the field order stays fixed while the request exchanges which field to type and which to quote as an image. A **pair** succeeds only with the right reference page, the requested fields in order, exact text and image content, and a natural stop on both answers. The words are English headwords, while questions in either collection may be in either language.

| Source | Writer | English | Chinese | Both | Type | Image | Given | Pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters | Index | 24 | 26 | 15 | 39 | 32 | 102 | 50 |
| Characters | Page | 26 | 27 | 17 | 39 | 29 | 101 | 53 |
| English words | Index | 15 | 6 | 5 | 39 | 50 | 22 | 21 |
| English words | Page | 18 | 8 | 4 | 39 | 45 | 27 | 26 |

English and Chinese give correct pairs among 64 families in each question language. Both requires all four answers for a family. Type and Image each count 64 single-channel controls. Given counts pairs with the right page supplied, out of 128. Pairs counts the same outcome from the pictured questions alone.

Page gained five character pairs and lost two relative to Index. On English entries it gained eight and lost three. Neither interval excludes zero. Both readers missed the registered requirement of at least half the pairs in each collection. Page also missed the single-channel drawing control for characters and gave up five of 64 English image-only answers relative to Index. The [earlier 2B writer](../inline-glyphs/) achieved 59 and 31 on the same development pairs. The change in model size does not isolate an architecture effect.

| Source | Question only | Page supplied | Page supplied, against Shift |
| --- | ---: | ---: | ---: |
| Characters | 2.34 (−1.56, 6.25) | −0.78 (−6.25, 5.47) | 60.94 (50.00, 71.09) |
| English words | 3.91 (−0.78, 9.38) | 3.91 (−0.78, 9.38) | 7.81 (2.34, 13.28) |

Values are percentage-point changes for Page against Index, with paired 95% intervals from 10,000 draws of whole families. The last column compares Page to itself with the visual part of each address cyclically displaced, while supplying the same correct page. Displacement preserves pairwise distances. **The mapping to the source matters.** That test cannot establish a benefit over training with the numbers alone.

## Where answers failed

| Source | Writer | Right page | Stopped | Text | Drawings | Both in order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Characters | Index | 146 | 237 | 136 | 136 | 127 |
| Characters | Page | 146 | 237 | 138 | 136 | 131 |
| English words | Index | 253 | 252 | 132 | 156 | 105 |
| English words | Page | 253 | 252 | 134 | 155 | 111 |

Each row covers 256 mixed requests. The component counts can overlap. Only 146 of the 256 character requests opened the correct page. Of the others, 91 opened a wrong page and 19 opened none. Supplying the page raised Page's complete character pairs from 53 to 101. In English the right page was already available for 253 requests and supplying it gained just one pair. The errors that remain there concern the choice of output form and the content itself.

All 768 original requests, including single-channel controls, were fixed before scoring. The two readers shared title lookup. The [output record](write.json) reports 16,030 writing decisions and no rank fallback. The [joint closure](sealed.json) preceded the grades. A separate implementation checked 3,840 logical outcomes and all 16 intervals. These data measure exact mixed replies on previously studied questions. They give no independent estimate of explanatory accuracy or of generalization to other layouts.

## Use on the research workstation

The page-conditioned writer remains an **opt-in** experiment. Its training weights and source books stay local. To use the public drawing atlas with the locally installed weights, start the [reading table](../../../docs/reading-table.md) with the alphabet extension.

```sh
ilm-visual --alphabet page --layout --auto
```

Open Illustrate with the original reader, turn on *Mix words and original marks*, and clear the private shelf option to use the atlas. The [command line](../../../equisymbol/learned_marks.py) also accepts a photographed question, glyph packet or token file via `--kind`. Use a new output directory.

```sh
python -m equisymbol.learned_marks --arm page \
    --ask "Show the oracle-bone drawing of 山 first, then its bronze inscription." \
    --follow "Are these drawings identical or different?" --out mountain-reading
```

The reply includes `answer.eqg` and `answer.png` when the model answers. When there are drawings, the next turn can use their anonymous stream in `drawings.eqg`. The [fresh deployment replay](use.json) matched 24 of 24 archived answers and performed four follow-up readings. The complete research configuration has 8,825,971,572 parameters including the backbone and shared readers. The adapter count alone does not measure whole-model cost.

## Computing cost

| Step | Seconds | Peak VRAM (GiB) | Whole board (kJ) |
| --- | ---: | ---: | ---: |
| [data](data.json) | 243.3 | — | — |
| [prefix](prefix.json) | 2154.1 | 17.29 | 571.2 |
| [trial](trial.json) | 47.7 | 16.34 | 4.9 |
| [fit-index](fit-index.json) | 1131.8 | 16.34 | 317.7 |
| [fit-page](fit-page.json) | 1162.7 | 16.34 | 319.6 |
| [replay-index](replay-index.json) | 84.5 | 17.29 | 7.8 |
| [replay-page](replay-page.json) | 47.4 | 17.29 | 5.5 |
| [write](write.json) | 1114.0 | 16.72 | 279.8 |
| [sealed](sealed.json) | 26.2 | — | — |
| [result](result.json) | 27.1 | — | — |
| [recount](recount.json) | 25.3 | — | — |
| [use](use.json) | 61.2 | 16.90 | 7.0 |

Each phase ran separately with one CPU thread and, where needed, one RTX 4090 D. Board readings span the indicated phase and exclude host energy. The two fits share the prefix preparation. Peak allocations belong to individual phases.
