# Two quantities, two questions

[Desktop guide](../../../docs/illustrated.md) · [Plan](protocol.md) · [Inputs](panel.json) · [Application](emit.json) · [Scoring](score.json) · [Source](../../../research/number_binding/)

On the technical caption, the larger desktop writer distinguished the phases in **10 of 10** calls. The compact reader was right on **5 of 10**. In the separate comparison on 60 development articles, the larger writer gained one English and two Chinese titles with both questions correct. Both intervals include zero.

## The phase named in the question

The [caption to Table 1](https://arxiv.org/pdf/2608.27370v2#page=6) gives 24 and 96 GPUs respectively. The last two requests use an altered copy with these counts exchanged. These ten requests repeat the [example that exposed the problem](../paper-caption/). They are excluded from the two article samples. Both columns on the right score just the respective desktop mode. A numeral with or without its unit earns credit.

| Input | Phase | Web | Quick quote | Ask a page | Quick right | Ask right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| image | 1 | 24 | 24 | 24 | Yes | Yes |
| image | 2 | 24 | 24 | 96 | No | Yes |
| text | 1 | 24 | 24 | 24 | Yes | Yes |
| text | 2 | 24 | 24 | 96 | No | Yes |
| picture stream | 1 | 24 | 24 | 24 | Yes | Yes |
| picture stream | 2 | 24 | 24 | 96 | No | Yes |
| typed stream | 1 | 24 | 24 | 24 | Yes | Yes |
| typed stream | 2 | 24 | 24 | 96 | No | Yes |
| counterfactual | 1 | 96 | 96 | 96 | Yes | Yes |
| counterfactual | 2 | 96 | 96 | 24 | No | Yes |

The browser, its offline copy and Quick quote all selected the two cells starting at offset 249 for both questions. Ask a page selected 249 for Phase 1 and 305 for Phase 2. These are zero-based glyph addresses. [Every returned citation](citations.json) could be recovered from the original input at the recorded location, on both image layers. For the four questions on the raster caption and its saved reading, the 4B writer's answer kept the two interpreted digits. Only the citation preserves the original cut. Reopen `citation/reading.eqr` to keep it.

## Human questions on a shared passage

We gave the installed application two complete questions about each paragraph. For this comparison it made glyphs from typed inputs. Each reader saw each question in isolation. We required a complete reply matching the first human annotation after Unicode normalization (NFKC) and removing whitespace. The two questions have different, uniquely printed digit sequences. In the intervention we swapped just those sequences and asked the same questions again. A changed value can conflict with other facts on the page. We use the edit only to test whether a reply follows the selected location.

| Set | Reader | Titles | Exact | Both | Repeated | Refused | Error | Digits | Two digits | Edited | All four |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | Quick quote | 30 | 53 | 25 | 0 | 0 | 0 | 55 | 26 | 53 | 24 |
| English | Ask a page | 30 | 56 | 26 | 0 | 1 | 0 | 56 | 26 | 55 | 23 |
| Chinese | Quick quote | 30 | 44 | 16 | 1 | 0 | 0 | 54 | 25 | 54 | 23 |
| Chinese | Ask a page | 30 | 45 | 18 | 0 | 0 | 0 | 56 | 26 | 54 | 25 |

Each title gives two original questions. Exact counts whole answers and Both counts titles with two exact answers. Repeated counts titles with the same nonempty reply twice. Refused counts incomplete or absent replies separately from request errors. Digits counts original replies containing exactly the requested digit run and no other digits. Two digits counts both such replies in a title. Edited counts digit matches after the exchange. All four requires both matches on both versions.

Of the 30 English titles, three gained both answers and two lost them with the larger writer. In Chinese six gained and four lost them. Sometimes the models picked the right number with different surrounding text. On the Chinese originals, for example, Ask a page selected the requested digits 56 times but supplied the complete annotated answer only 45 times.

| Set | Endpoint | Gained | Lost | Points | Low | High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Both | 3 | 2 | 3.33 | -10.00 | 16.67 |
| English | Two digits | 2 | 2 | 0.00 | -13.33 | 13.33 |
| English | All four | 3 | 4 | -3.33 | -20.00 | 13.33 |
| Chinese | Both | 6 | 4 | 6.67 | -13.33 | 26.67 |
| Chinese | Two digits | 3 | 2 | 3.33 | -10.00 | 16.67 |
| Chinese | All four | 5 | 3 | 6.67 | -10.00 | 23.33 |

Changes compare Ask a page minus Quick quote, resampling whole titles together 10,000 times per language (PCG64, seed 30270631). Low and high delimit the paired 95% percentile interval. These intervals describe this selected task. Both collections were used in earlier development and prior exposure during pretraining is unknown.

The caption answers alone would give a misleading impression of the gain. Neither lower limit for the primary score was positive, and the direction on the edited pairs differed between the two languages. We left the two reading options available. Quick quote can run on a CPU during training. Ask a page uses the 4B writer and can decline.

## What the application returned

The job list has 500 requests and took 368.8 seconds through the installed executable. Each mode was called first equally often. We retained 1996 paired streams, including the inputs, questions and any citations. We then reopened the archived streams and looked for the answer as a contiguous strip. Both requires the same place in both layers. A reply copied accurately from the wrong part of the page can pass this check.

| Mode | Calls | Complete | Replies | Both | Reading | Original | Timed | Load s | Total s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ask a page | 250 | 248 | 248 | 244 | 248 | 244 | 250 | 37.67 | 127.59 | 0.327 |
| Quick quote | 250 | 250 | 250 | 250 | 250 | 250 | 250 | 1.11 | 215.52 | 0.718 |

Load is the recorded model opening time. Total and median use the application's per-request measurements, distinct from the total process wall time. These costs include the caption cases. The two modes produced identical input packets on 240 of 240 article questions and identical question packets on 240. The controller's resource record excludes the separately bounded application. One RTX 4090 D was available to the writer.

## Selection

Of 38 qualifying [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) titles and 30 qualifying [CMRC](https://github.com/ymcui/cmrc2018) titles, the first 30 per language by a fixed hash were retained. The two annotated answers had identical surrounding text after replacing the digits on 25 English and 3 Chinese items. The exact wording criterion can penalize a missing unit or an alternative spelling. The source passages, questions, labels and full responses stay private.

**Reproduction.** Run `python -m research.number_binding.citations` with the SHA-256 of `score.json` and access to the archived local streams in a clean evidence directory. The check compares the actual cells in each reply and citation with the corresponding interval, independently of the numerical answer grade.
