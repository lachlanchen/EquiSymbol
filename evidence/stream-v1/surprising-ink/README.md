# A reader for a gap in Chinese print

[Model](../../../equisymbol/visual_dialogue/gap_reader.py) · [Single-glyph program](../../../equisymbol/read_gap.py) · [Phrase program](../../../equisymbol/read_phrase.py) · [Method](method.md) · [Registration](protocol.md) · [Lean](../../../research/formal/GapOdds.lean)

Cover a mark and ask what should sit between its neighbours. Reveal the mark and ask whether it is unusual enough to be an error. In a question about the history of a character, the very same unusual mark could be the character the reader wants to keep. These are three different decisions.

The reader can suggest a missing mark or choose between equally long phrases. It leaves the rest of the question in its original pixels. **Use it for inspection.** On the seven-domain spelling test its automatic editor changed more correct lines than it completely repaired. Editing without an explicit request is disabled.

## Run locally

One sparse installation serves both programs. Use Linux, Python 3.10, Pillow with RAQM and the Debian packages `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. The measured [283 project files](minimal/manifest.json) occupy 84,557,823 bytes with the list itself. This excludes Python, dependencies, system fonts and the local specimen cache used for unframed images. The programs run on CPU.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git gap-reader
cd gap-reader
git show HEAD:gap-reader-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python -m pip install -r requirements-reader.txt

python -m equisymbol.read_gap --text '展览馆每周一闭□，节假日除外。' --slot 8 --out museum
python -m equisymbol.read_phrase --text '做人要□□□□，说到做到。' \
    --choices 言而有信 纸上谈兵 东张西望 --out promises
```

These [two](minimal/museum/) [runs](minimal/promises/) from the sparse package both returned well-formed glyph streams. Both readings were poor. The museum reader chose **幕** after 闭, where a notice of weekly closure calls for 馆. Given a sentence about keeping promises, the phrase reader chose **纸上谈兵** over 言而有信. These are illustrations written for the installation check. Neither contributed to the benchmark.

![Returned museum notice](minimal/museum/answer.png)

![Returned sentence about keeping promises](minimal/promises/answer.png)

Choose one input in either program. `--text` prints the line. `--tokens ids.json` prints a sequence such as `{"vocabulary":"native","ids":[...]}` after decoding. `--glyphs line.eqg` reads the supplied glyphs and discards their labels. `--image line.png` recovers framed cells or estimates the cuts in square print around 28 pixels high. The latter builds a local type index on first use. Failed cuts, unknown symbols and the limited range of sizes and faces all restrict its use on scans. The ordinary input paths require neither an image upload nor a separate language model.

Positions start at one. For a single mark, omit `--slot` to inspect the positions without proposing a replacement. For phrases use one run of □ or specify where the replacement begins. Instead of `--choices` use `--strips` with a list of packets, or `--pictures` with a list of images. Each choice must have the same length, from one to sixteen marks. Only the four-mark rule enters the [idiom study](../idiom-paths/protocol.md). The result includes the selected marks, the original line with the proposed replacement, and a record of both directional scores. Unknown marks can make different drawings indistinguishable to the scorer. The program flags these collisions.

Open `answer.png` to read the answer. Use `answer.eqg` as the next input. For an unknown shape the packet retains its actual pixels. The optional interpretation in `reading.json` can be missing. The probabilities in the single-mark program are the predicted distribution over the training alphabet. The phrase program reports relative scores, whose scale has no confidence interpretation.

## Do shapes help?

We trained two [eight-block visual readers](../../../equisymbol/visual_dialogue/gap_reader.py) from the same initial state. Each has 17,914,496 learned parameters. It receives 20 × 20 grey ink, reads left to right and right to left with shared weights, and combines the states just before they see the target. No spelling embedding enters the sweeps. The 8,192 output coordinates can be treated as the vertices of a centred regular simplex. A full untied output matrix remains in both models. The simplex alone saves no parameters.

Each arm drew from [4,194,304 windows per corpus](train-data.json) in MiniMind and Chinese Wikipedia. Screening removed documents that matched protected sequences, including material on either side of a spelling pair. The 20,480 updates per arm exposed 323,407,160 unpadded positions and supervised 83,886,080 predictions. These counts include repeats. Every position, font and target draw matched across runs. Both typefaces were used during training. In the [control](permutation.json) each input mark received its picture according to one fixed random permutation, with the prediction target held fixed. Only the open class was fixed by design. This tests the association between a symbol and its appearance, while allowing the reader to learn identities from arbitrary pictures.

On a 4090 D the [assigned](meaning.json) and [permuted](permutation.json) runs took 1,191.47 and 1,191.78 seconds of training respectively, with peak allocations of 8,663,597,056 bytes. The two board counter intervals measured 356,710 and 356,805 joules. These whole-board readings exclude host energy. Neither duration includes the preparation of the language streams or the subsequent evaluation.

### Correcting a sentence without the error location

All seven domains of [LEMON v2](https://github.com/gingasan/lemon/tree/5279eb90322806ea821cf922ad96a74b1fe761cf/lemon_v2) contribute 22,252 rows with 22,197 distinct printed sources. The academic research material and individual responses stay local. We count all 11,135 lines needing correction and all 11,117 clean lines, including 518 mismatch-length and 15 unrenderable comparisons in the full population. No item was malformed. The experiment prints the source and allows one substitution or an unchanged line. Correction F1 compares the number of **complete** repairs with all changed lines and all lines needing correction. Leaving a clean line alone earns no repair credit.

| Face and reader | Changed | Repaired | Changed clean | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Sans, assigned | 5,337 | 1,123 | 1,783 | 21.04% | 10.09% | 13.64% |
| Sans, permuted | 5,402 | 1,129 | 1,775 | 20.90% | 10.14% | 13.65% |
| Sans, adjacent counts | 9,802 | 744 | 4,009 | 7.59% | 6.68% | 7.11% |
| Sans, marginal counts | 563 | 0 | 275 | 0 | 0 | 0 |
| Serif, assigned | 5,304 | 1,127 | 1,777 | 21.25% | 10.12% | 13.71% |
| Serif, permuted | 5,493 | 1,138 | 1,822 | 20.72% | 10.22% | 13.69% |

Across 10,000 paired resamples of printed sources within domain, the gain over the adjacent-count reader was 6.53 F1 points in sans (95% interval 5.84 to 7.20) and 6.60 in serif (5.92 to 7.29). The intervals against permuted pictures crossed zero in both faces (−0.59 to 0.56 and −0.53 to 0.58). After removing the 462 short cases, the sans gain over adjacent counts remained 6.54 points and the difference from permuted pictures remained unresolved. The two trained faces and the single permutation limit the scope of the result.

The assigned reader found the right position on 3,458 of 9,374 single substitutions when required to make a proposal in the first face. It got the whole edit on 2,271. When allowed to decide whether to intervene it left 7,581 incorrect lines untouched and changed 2,431 others without repairing them. A changed clean line cost the same as an uncorrected line in the overall accuracy calculation. Only 10,447 of 22,252 final comparisons matched. The rule misses both the 50% precision and 5% clean-error requirements.

| LEMON partition | Lines | Repairs | Clean errors | Assigned F1 | Permuted F1 | Adjacent F1 |
|---|---:|---:|---:|---:|---:|---:|
| car | 3,410 | 207 | 235 | 16.02% | 16.37% | 8.39% |
| cot | 1,026 | 82 | 31 | 25.47% | 24.24% | 11.36% |
| enc | 3,434 | 276 | 191 | 21.17% | 20.48% | 10.56% |
| gam | 400 | 8 | 66 | 5.80% | 5.19% | 3.35% |
| mec | 2,090 | 94 | 159 | 12.03% | 11.32% | 6.36% |
| new | 5,892 | 301 | 481 | 13.87% | 14.68% | 8.96% |
| nov | 6,000 | 155 | 620 | 6.96% | 6.93% | 3.08% |

These are first-face counts. See the [source inventory](enrol.json), [joint readings](emit.json), [pixel verification](verified.json), [full table](result.json) and [independent recount](recount.json). The shared run took 33.62 and 33.39 seconds per face including all four rules and record writing, after 8.00 seconds of loading. Network and count scoring together accounted for 11.62 and 11.53 seconds. Those figures describe the shared experiment. A single request also incurs input handling and, for an unframed image, optical segmentation.

## When an unexpected character is the question

A name in a question about writing can appear where ordinary usage suggests a different mark. A reader should keep that character. The [same eye](meaning.json) assigns a probability to every eligible printed character at its position, given the neighbouring glyphs. With a uniform prior on the subject, a low probability is evidence that a writer deliberately inserted this character. We use that evidence to open an illustrated entry. No page title is available to the selector. Real gaps in the catalogue test whether the reader will reach for a different picture.

The [camera](subject-method.md) takes the paths between marks with low total ink and spacing cost. It accepted all 488 new Chinese questions, reading 474 entire lines exactly. It deferred **all** 488 English questions to the existing Change reader. Direction and caption networks were unchanged throughout. In either language, the reader has to recover the right heading. For an available entry, every drawing, its position and the stop must also match. For an unavailable entry, the exact heading must be followed by an unsuccessful lookup and no illustration.

| Subject policy | Chinese heading /488 | English heading /488 | Complete drawings /488 | Named missing /488 | Wrongly illustrated missing /488 |
|---|---:|---:|---:|---:|---:|
| Coordinate | 181 | 471 | 201 | 336 | 128 |
| Change | 134 | 470 | 191 | 305 | 149 |
| First eligible | 58 | 470 | 170 | 266 | 184 |
| Marginal | 400 | 470 | 242 | 474 | 4 |
| Adjacent | 438 | 470 | 264 | 478 | 1 |
| Permuted eye | 440 | 470 | 267 | 477 | 2 |
| Assigned eye | **451** | 470 | **270** | **479** | **0** |

These 976 requests cover 122 new pairs of headings and 16 sets of new phrasings. On the 488 Chinese questions the assigned eye gained 279 readings over Coordinate and lost nine. The 55.33 point advantage had paired 95% intervals of 47.33 to 63.32 points over heading pairs and 35.54 to 74.20 over phrasing groups. It gained 51 against Marginal and lost none. The respective intervals were 7.17 to 13.93 and 6.82 to 14.29 points. Against the adjacent rule the difference was only 13 headings. Against the permuted reader it was 11, with both intervals including zero. The evidence supports using context for the heading. It leaves the contribution of the natural character assignment unsettled.

The [registration](subject-method.md) allows a recommendation for heading selection on this material. The rest of the reader has substantial limitations. The new reader found 442 of 488 **available** headings. Only 270 complete ordered answers followed. The direction network chose correctly on 281/488 Chinese and 314/488 English instructions across available and missing headings. Chinese forward and reverse completions were 58 and 59 of 122 respectively. English gave 70 and 83. Only 12 of 122 pairs passed all four available requests and 11 passed all eight requests including missing entries. Even with zero false illustrations of missing headings, 31 existing requests returned drawings of another character.

On the repeated 1,024 questions, Chinese heading counts were 470/512 for the assigned eye, 480 for the permuted eye and 329 for Coordinate. Full ordered replies were 288/512 for the assigned eye and 260 for Coordinate. These are diagnostics on material previously used for evaluation.

The new-panel run took 299.74 seconds shared across seven readings. Within it, candidate segmentation took 101.63 seconds, the original point readers 147.81, contextual scoring 4.15 and catalogue operations 31.93 seconds. These are components of a shared pass with cached pictures. The two local catalogue files occupied 323,449,728 bytes. The optical index contained 119,515 views with 120,471,120 bytes of shapes and 57,367,200 bytes of thumbnails. The two pointer networks have 749,355 parameters each. The caption and direction readers add 102,290 and 850,219. See [inventory and timing](transfer.json), [independent pixel checks](readings.json) and [both cohorts with the paired intervals](transfer-result.json).

## What changes when the sentence changes?

In these [sixteen authored lines](lines.json) the requested position is known. Each pair shares a left side. A different right side can call for a different missing mark.

| Request | Actual writing |
|---|---|
| ![Before leaving the vehicle](examples/7a/clean.png) | ![First reading](examples/7a/photo/answer.png) |
| ![After leaving the vehicle](examples/7b/clean.png) | ![Second reading](examples/7b/photo/answer.png) |
| ![A bottle](examples/1a/clean.png) | ![First incorrect reading](examples/1a/photo/answer.png) |
| ![A box](examples/1b/clean.png) | ![Second incorrect reading](examples/1b/photo/answer.png) |

These show an ordinary success and the first pair of misses. The eye chose 前 and 后 in the travel instructions. It used 天 for both a bottle and a box. All five input modes gave 9/16 first choices. Typed, native token and glyph inputs produced the same source pictures and predictions. The clean raster and the second, distorted face retained every mark outside the requested gap (269 positions each). The correct glyph appeared among five suggestions in 12 lines for the first face and 13 for the second. Only three pairs on the first face and four on the second had both right. These small [application checks](lines-result.json) were selected before running the public program. They measure neither open-ended conversation nor unassisted error detection.
