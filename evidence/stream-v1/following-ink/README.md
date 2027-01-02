# Writing Chinese from an English picture

[Study design](protocol.md) · [Training](training.md) · [Mathematics](theory.md) · [Learning code](../../../research/following_ink/) · [Glyph writer](../../../equisymbol/following_ink/) · [Application test](application.md)

The larger bilingual writer preserved six of 32 complete meanings in a masked reading, compared with four for the earlier writer. It recovered **28 of 57** complete digit sequences on typeset sentences. The earlier writer recovered 36. Neither the translation threshold nor the added copy route qualified. The model remains a research option.

## What the writer sees

The camera returns paired strips of source pixels and proposed glyphs. A reversible English run dictionary groups recognized letters. The proposal retains an unknown mark where no name is available. A causal network scores 8,286 physical marks and stop. It can also point to English input cells. The probabilities of all routes to a mark are added before selection. After writing one glyph, the system reads its image back to obtain the next input. Stop is an independent action. The returned glyphs are saved with their own image layer.

All 28 causal layers started from [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The new lookup has 99,109 rows for English runs, glyphs and controls including 95 shared marks. The original model had 596,049,920 tied parameters. This writer has 440,467,456 in the body, 101,487,616 in the shared table and 277,761 in the new route. We updated all 542,232,833. The comparison to the [64.8 million parameter model](../ink-translation/) changes training history, architecture and scale together.

We took one pass through 320,511 News Commentary, 369,694 TED2020 and 666,545 OPUS-100 pairs. Among 1,358,079 records searched before fitting, two matched WMT25 English windows and were excluded. We held out 1,327 for calibration. The fixed schedule used damaged input on 452,250 examples. The [training record](fit.json) covers 19,617 updates, 127,897,712 source marks, 34,849,210 compressed inputs and 41,263,562 target decisions. One RTX 4090 D took 3572.8 s for optimization. The measured interval including initialization and saving took 3586.4 s and used 0.297 kWh at the board. Peak allocated GPU memory was 13.51 GiB. Host energy was unavailable.

## A prospective document check

The [WMT25 General MT](https://github.com/wmt-conference/wmt25-general-mt/tree/2fc0874d85278d8c7e0807951e54d8422e7957e4) panel contains every English document with a simplified Chinese reference. We retained 62 speech, 14 news, nine social and two literary documents in full. Its 205,829 source characters were divided into 1,103 ordered sections with 118 unsupported marks. We supplied section boundaries and typeset each input separately. The [camera](camera.json) read 1034 sections exactly under the writer's input convention. It processed 204,813 display positions after normalization with 163 edits relative to the encoded inputs. This is a comparison to the supported input representation, which can already have lost information. All replies are concatenated within document before scoring. This exercise measures neither visual discovery of sections nor long-context translation. Pretraining exposure is unknown.

The two [WMT24++ development panels](../ink-translation/reservation.json) reuse 329 typeset inputs and 43 localized screenshot regions. The screenshot regions had been identified with an external recognizer. Its transcription is unavailable to the model. The earlier writer used its original weights. Generator disables source pointing at inference in the new model. Mixture uses all routes. Every comparison keeps the inputs fixed.

| Panel | Writer | Typed | Image | Pooled | Switched | Nonempty stops | Digit runs |
|---|---|---:|---:|---:|---:|---:|---:|
| WMT25 | Earlier | 0.2174 | 0.2173 | 0.2173 | 0.0687 | 1090/1103 | 11/13 |
| WMT25 | Generator | 0.2216 | 0.2218 | 0.2218 | 0.0665 | 1088/1103 | 9/13 |
| WMT25 | Mixture | 0.2218 | 0.2216 | 0.2216 | 0.0663 | 1089/1103 | 9/13 |
| Printed | Earlier | 0.2013 | 0.1997 | 0.1997 | 0.0164 | 328/329 | 36/57 |
| Printed | Generator | 0.2124 | 0.2123 | 0.2123 | 0.0151 | 324/329 | 28/57 |
| Printed | Mixture | 0.2124 | 0.2123 | 0.2123 | 0.0151 | 324/329 | 28/57 |
| Screens | Earlier | 0.1988 | 0.1894 | 0.1895 | 0.0128 | 43/43 | 1/3 |
| Screens | Generator | 0.2095 | 0.1956 | 0.1956 | 0.0121 | 43/43 | 2/3 |
| Screens | Mixture | 0.2095 | 0.1952 | 0.1952 | 0.0121 | 43/43 | 2/3 |

Typed and Image give mean chrF2, averaging per-order scores over orders one to six. Pooled combines precision and recall after averaging over orders. Switched scores the reply to another pictured source. Stops count sections. Digit runs require the full sequence of source digits in order on eligible inputs. Blank replies have zero credit. Pooled and switched use the pictures.

### Paired image differences

| Panel | Mixture − earlier | Mixture − generator | Mixture − switched |
|---|---:|---:|---:|
| WMT25 | [-0.0014, 0.0102] | [-0.0014, 0.0009] | [0.1436, 0.1675] |
| Printed | [0.0003, 0.0251] | [-0.0006, 0.0006] | [0.1771, 0.2189] |
| Screens | [-0.0216, 0.0364] | [-0.0012, 0.0000] | [0.1496, 0.2182] |

The 95% percentile intervals resample whole documents 10,000 times, including all their evaluated sections, with PCG64 seed 30270228. On the 85 WMT25 documents with no detected overlap in the older data, the paired gain over the earlier system has limits [-0.0023, 0.0098]. The paired fraction of complete digit sequences gained by adding source pointing on the 57 selected development inputs has limits [0.0000, 0.0000].

The gain of 0.0126 over the earlier writer on the reused typeset set has a positive lower limit. The smaller document gain of 0.0043 includes zero. Neither pictured mean reached 0.25. The sentence-level digit result missed 36/57 and switching off the new route left the total at 28/57. Six of ten local checks passed. Switched sources lost substantial character agreement, so dependence on the input and faithful translation give different answers here.

| Document writer | Correct among emitted runs | Found among reference runs | Recovered among shared runs |
|---|---:|---:|---:|
| Earlier | 210/297 | 210/252 | 193/221 |
| Generator | 209/300 | 209/252 | 188/221 |
| Mixture | 213/305 | 213/252 | 192/221 |

Runs are counted with repetitions. The last ratio conditions on agreement between the English original and Chinese reference. Neither a translated number nor a matching string guarantees factual agreement.

### What could a reader use?

| Writer | Sections | Whole with stop | Partial | Miss |
|---|---:|---:|---:|---:|
| Earlier | 32 | 4 | 20 | 8 |
| Mixture | 32 | 6 | 25 | 1 |

One bilingual model acting as investigator read the first section of each of 32 documents in a separately hash-ranked sample balanced across available genres. The 64 distinct cards showed the source and one anonymous reply. The investigator knew the design and had no reference or system labels in view. [Grades](ballot.json) were fixed before numerical comparison. A substantive loss of attribution, date, qualification or meaning precludes a whole judgment. There was no independent human reading.

The larger model reduced misses from eight to one. It still needed substantive repairs on 25 replies. Lost attributions, team and product names, dates and word senses were consequential even when fluency was good. Of the 32 sources, 11 were speech, ten news, nine social and two literary. The judgments describe only these first sections.

## How far can one move the gate?

| Pictured input | Sections | Changed paths | Changed wordings | Decisions | Ties | Min radius | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| WMT25 | 1103 | 79 | 38 | 69933 | 0 | 0.016450 | 1.000000 |
| Printed | 329 | 13 | 13 | 10863 | 0 | 0.063728 | 1.000000 |
| Screens | 43 | 3 | 3 | 1348 | 0 | 0.050608 | 1.000000 |

At each prefix, reduce the learned gate by a common fraction. The score of each glyph then moves on a straight line between the mixture and generator values at that prefix. The first rival crossing over the original trajectory bounds how far the policy can move before the output changes. Values at a crossing depend on tie order. A radius of one reaches the generator endpoint. The [proof and numerical convention](theory.md) separate the same-prefix comparison from a new free trajectory. Mean copy mass over target positions in training was 0.149%.

Across 1,531 distinct compressed inputs the source route changed 102 action paths. Of the 86,790 decisions, 12,868 winners also had a source address and 11,459 had more than one. No endpoint change was explained by a top tie. The complete decoder including pixel feedback took 76.64 s for the mixture and 74.09 s for the generator on the same GPU. The earlier writer reused 359 answers and generated 1,172, so its measured 22.99 s is a different amount of work.

## Reading the result again

The [original notice](../../../equisymbol/ink_translation/ui/group.png) has a Tuesday library meeting and a Friday museum visit. The [earlier writer](../ink-translation/examples/desktop-reply.png) lost Friday. The new model wrote both days. The glyph input, print, tokens, typed text and saved reading yielded the same wording. Reopening the [new answer](examples/desktop-translation.eqr) let the reader select [绿街图书馆](examples/desktop-follow1.eqr) and [城市博物馆](examples/desktop-follow2.eqr) for the two questions. Changing Tuesday to Thursday changed 周二 to 周四. The illustration is authored and the reader can still quote a translation error.

![The unedited glyph strip returned by the bilingual writer for the two-place notice](examples/desktop-reply.png)

The [application](examples/desktop-writer.png) uses the newer combined camera. All twelve benchmark input packet hashes differed from the original camera. The answers and stops matched on all eight typeset examples and three of four localized screen regions. None inherits a full-path score. In the [separate edit](examples/desktop-edit.png) we replaced the first time digit with 9. The subsequent probability changed even though the remaining marks did not. These software checks do not qualify the model for normal use. The earlier [browser reader](https://lachlan.lazying.art/EquiSymbol/read-page.html) remains available for quotation.

The [score](score.json), [independent numerical replay](audit.json), [visual checks](verification.json) and [application record](browser.json) bind the actual outputs by digest. Benchmark wording, replies and checkpoint remain on the workstation. Only authored demonstrations are shown here.
