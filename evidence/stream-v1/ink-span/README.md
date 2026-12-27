# Reading by pointing to the original ink

A reader looking for an exact quotation can return a piece of the source page. It has to find both ends, preserve the marks between them and stop. On 182 two-question novel passages the small predictive reader got 36 completely right. The 8B writer got 44. On 93 examination passages the figures were nine and 18. Both questions had to be answered correctly in both prints. **The compact reader passed the size test and missed both reading criteria.** It remains an experimental choice.

[Question](protocol.md) · [Training](implementation.md) · [Photographs and exclusions](panels.json) · [Results](result.json) · [Independent replay](recount.json) · [What the math supports](theory.md)

## An example anyone can inspect

![Chinese question about the weekend closing time. The model returns the weekday closing time instead.](desk/first.png)

The returned 六点 is a real crop from the page. It is the wrong answer. The text states that the library closes at four on weekends. [All eight authored questions](desk.json) are shown in order, including the first error. The controls for a photograph, a complete form, tokens, glyphs and a reopened stream returned exactly the same answer bytes on that first page. A change in representation can preserve a mistake. [Access checks and interruptions](access.md) · [English controls](desk/english.png) · [Narrow screen](desk/mobile.png).

The following commands use local trained states. The web application binds to loopback. The code never asks for a reference answer.

```bash
python -m equisymbol.ink_span --study predict --serve --port 8199
python -m equisymbol.ink_span --study predict --passage '周四下午有画展，周五上午有讲座。' --ask '什么时候有讲座？' --out local-reading
python -m equisymbol.ink_span --study predict --form page.png --out photographed
```

A complete form uses the visible labels 資料：, 問題： and 回答：, in that order. For separate inputs choose `--passage` or `--ask` and append `-image`, `-glyphs`, `-file` or `-tokens` to the option as needed. Host files remain local. Keep original PNGs and EQG packets, including a form the dictionary cannot identify. Inspect the selection on the original image before relying on the answer. It can only quote a contiguous span up to 128 visible positions. It has no general abstention test for an unanswerable question.

## What was measured

| Reader | Novels, pages /182 | Novels, images /728 | Exams, pages /93 | Exams, images /372 |
|---|---:|---:|---:|---:|
| 8B Plane | 44 | 398 | 18 | 190 |
| Full optical ancestor | 22 | 257 | 9 | 128 |
| Direct student | 37 | 347 | 10 | 141 |
| Predicted-state student | 36 | 340 | 9 | 146 |
| Same student, single best optical class | 35 | 338 | 9 | 146 |

The native text ancestor answered 129/364 novel questions and 66/186 examination questions, with both correct on 25 and nine passages. Both compact students gave zero credits under erasure of either the question or the passage. Among 14 intact photos whose accepted answer needed a mark outside the physical inventory, both students got two pictures right. They could copy unfamiliar symbols because output uses the observed ink.

A visual answer had to reproduce the target ink at its actual source locations. The 8B comparison is a free answer with a spelling and termination check. Each image was presented alone. The original trials are reused. Exposure through pretrained weights is unknown. A second calculation repainted expected ink and stamped the emitted EQG crops at their original positions. The [closure](closed.json) precedes grading of all 8,800 visual calls. Across 10,000 paired passage draws the 95% intervals for prediction minus Plane were [−11.54, +2.75] percentage points for novels and [−19.35, 0] for exams. Against direct training the intervals were [−3.30, +2.20] and [−3.23, 0]. Neither latent prediction nor soft directions has established a gain on both tasks.

## Training and use

The scanner saw 524,288 synthetic lines containing 12,582,912 marks and 65,536 region examples. It locates centres on raw strips, proposes an optical distribution and infers whether each mark belongs to the question, the passage or the form. The language stack receives posterior averages of semantic directions. Its pretrained starting point was [CKIP's Chinese question reader](https://huggingface.co/ckiplab/bert-base-chinese-qa/tree/77b858271f8926e3768410e3f8694454bf4c9314). It uses eleven of the twelve contextual layers and a two-coordinate output. No text decoding or comparison with a supplied answer is needed to issue the crop.

For each arm, 11,633 original [BiPaR](https://aclanthology.org/D19-1249/) training questions in two prints gave 23,266 sheets per pass. We kept 4,365 updates per arm, three passes, one RTX 4090 D. The [direct](direct.json) and [predictive](predict.json) runs took 298.8 and 418.3 seconds and consumed 81.6 and 112.6 kJ of whole-board energy during their measured intervals. Both used the same ordering, starting weights and masked examples. Only one propagated the masked representation gradient. The earlier [optical fit](scan.json) took 72.5 seconds. The visual student has 78,364,418 context parameters and 6,070,272 stored context constants. The optical model contributes 1,400,114 parameters and 1,786 constants. This gives **85,836,590 stored coefficients**, 0.979% of the 8,767,123,696 parameter reference (a factor of 102.14) and 84.4% of the 101,678,594 parameter text ancestor. This comparison is restricted to a quotation specialist. General writing, training cost, wall time and quality are different comparisons.

The [code](../../../research/ink_span/) and [synthetic visual weights](../../../models/glyph-stream/ink-span/) are available separately. Keep the pretrained model's GPL-3.0 terms and each collection's source terms with the work. The classroom material, trained language states and raw research images are private. To reproduce in an authorized workspace run the modules for the alphabet, ancestor, scanner, course, matched fits, panels, reading and text baseline. Supply the recorded SHA-256 of each input receipt named in the [closure](closed.json) and its dependencies. Reproduce [grade](../../../research/ink_span/grade.py) and [recount](../../../research/ink_span/recount.py) only after sealing both readers' answers. The second collection uses the [C³ authors' release](https://github.com/nlpdata/c3).

## Speed on the same 128 photographs

The [timing plan](clock.md) fixed sixteen documents in each collection, with both questions in both typefaces. Both models read each picture alone on the same RTX 4090 D in separate processes. Warm time runs from the opened image through the returned EQG and display image, including termination. All 256 calls matched their respective earlier responses. A correct answer in the table is a single question on a single photograph. The stricter four-answer measure above tests an entire document.

| Collection | Correct, Plane / Predict | Seconds, Plane / Predict | Time ratio, 95% paired interval |
|---|---:|---:|---:|
| Novels | 41 / 43 | 40.287 / 0.725 | 55.58× [46.45, 66.13] |
| Exams | 34 / 28 | 59.550 / 0.895 | 66.56× [58.56, 74.91] |
| Both | 75 / 71 | 99.837 / 1.620 | 61.65× [55.27, 68.35] |

The [matched clocks](cost.json) give 1.28 and 79.04 answers per second from single-image requests. The whole board used 14,603.67 and 265.99 joules from the end of warm-up through the last reply, including validation and Python overhead. This is a 54.90× ratio on this workload. The [larger](clock-plane.json) and [compact](clock-compact.json) processes record separate load, warm-up and memory costs. The first attempt at the larger clock stopped before the first call because CUDA had been initialized before device acquisition. The repeated run took the model's normal exclusive lease. The 100× latency criterion failed. The 102.14× parameter difference includes the benefit of restricting the form of the answer.

An initial browser verifier tried to evaluate a string under the page’s content security policy. The policy blocked that check. The successful verifier waited for the actual button to become available, keeping the deployed policy intact.
