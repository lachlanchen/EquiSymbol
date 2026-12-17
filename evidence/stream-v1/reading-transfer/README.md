# Learning to answer two questions about the same page

[Enrollment](protocol.md) · [Training rule](training.md) · [Methods and corpus](corpus.md) · [Question selection code](../../../research/reading_transfer/corpus.py) · [Score and paired intervals](result.json)

Broader supervision improved the chance of finding one answer on a printed page. The improvement came mainly from Chinese. On clean Chinese reviews, for instance, the original visual reader located 24 of 256 answers and the two continuations located 35 and 36. A harder test requires each reader to find **both** answers on each page, without being shown any options. The gains on that test were uncertain. The earlier reader remains the default.

## What changed

All three pictured comparisons here use the fixed Joint line camera. The original condition uses the untouched reader with that camera. The installed application retains its separately selected Local camera. Both fits began with the same [Shared visual encoder](../glyph-context/). Each traversed [335,002 questions](population.json) twice. Each traversal included 45,842 pairs on identical source pages with disjoint acceptable answers. Both fits made 20,954 updates to 1,596,130 parameters in the final layout, attention and selection layers. The camera, recurrent visual field, spelling and writing parameters stayed fixed. Checkpoint selection used the last update.

Ordinary learned to concentrate probability on any correct position. Interaction also learned to prefer assigning each of two answers to its own question over reversing them. The [extra term](training.md) cancels additive question and answer preferences. A model could solve that comparison while giving most of its probability to a third phrase. The evaluation therefore used its own unrestricted selections.

## Answer locations and spelling

Every collection has 128 documents with two questions. Counts in the four middle columns give individual correct answers in that collection. The primary visual measure requires the selected ink to cover the correct source location. Spelling checks the optional transcription separately. The generator supplies a string and has no source-location score. Its row gives exact wording after removing whitespace, including the requirement on both questions in the Pairs column. The glyph condition supplies each mark separately and bypasses page segmentation.

| Input | Reader | English news | English reviews | Chinese news | Chinese reviews | Total / 1,024 | Pairs / 512 | Spelling | Location and spelling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glyph | original | 159 | 90 | 53 | 23 | 325 | 83 | — | — |
| glyph | ordinary | 162 | 93 | 61 | 33 | 349 | 84 | — | — |
| glyph | interaction | 162 | 93 | 62 | 33 | 350 | 85 | — | — |
| clean | original | 152 | 76 | 62 | 24 | 314 | 65 | 287 | 287 |
| clean | qwen | 136 | 82 | 36 | 15 | 269 | 57 | — | — |
| clean | ordinary | 155 | 77 | 67 | 35 | 334 | 71 | 307 | 307 |
| clean | interaction | 155 | 79 | 67 | 36 | 337 | 73 | 311 | 311 |
| jpeg | original | 156 | 83 | 58 | 26 | 323 | 71 | 294 | 294 |
| jpeg | qwen | 131 | 80 | 42 | 17 | 270 | 50 | — | — |
| jpeg | ordinary | 152 | 81 | 71 | 36 | 340 | 73 | 310 | 310 |
| jpeg | interaction | 151 | 79 | 70 | 36 | 336 | 73 | 306 | 306 |

On clean pages Interaction located 337 answers and spelled 311 answers correctly. Its 26 losses at transcription illustrate why a quoted picture and its text need separate tests. On these same pages it found 91 correct locations with the question erased. All 512 pages were used in earlier evaluations. The four repeated pretraining matches are removed only in the final sensitivity column.

## Did the additional objective help?

Differences in percentage points use a paired bootstrap over documents, 10,000 draws, stratified by collection. Both print views receive equal weight within each document. Brackets give 95% percentile intervals. Each collection column gives the difference for individual answers. The final column repeats the two-answer analysis on 508 pages.

| First minus second | Pairs | Individual | English news | English reviews | Chinese news | Chinese reviews | Pairs, 508 pages |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interaction − ordinary | 0.20 [-0.29, 0.78] | -0.05 [-0.44, 0.34] | -0.20 | 0.00 | -0.20 | 0.20 | 0.20 [-0.30, 0.78] |
| ordinary − original | 0.78 [-0.59, 2.15] | 1.81 [0.49, 3.13] | -0.20 | -0.20 | 3.52 | 4.10 | 0.79 [-0.50, 2.18] |
| interaction − original | 0.98 [-0.49, 2.44] | 1.76 [0.44, 3.08] | -0.39 | -0.20 | 3.32 | 4.30 | 0.99 [-0.39, 2.47] |

Both continuations improved the average individual score over the original reader. All three paired intervals for the primary two-answer endpoint include zero. In particular the comparison between the two fits does not establish a benefit from the extra objective. Intervals condition on these fitted systems and these collections.

## Compute and limitations

[Ordinary](ordinary.json) took 334.1 s and [Interaction](interaction.json) took 338.9 s on one RTX 4090 D, each peaking at 5,894,125,056 allocated device bytes. Board counters over the training intervals increased by 96.70 and 97.68 kJ. They include any concurrent board use and exclude host energy. These are additional training costs. The figures exclude the [preparatory trial](trial.json), pretraining, data preparation and evaluation. [Prediction](freeze.json) took another 489.1 s across 12,288 primary responses and 1,536 timed calls. Original predictions and addresses are retained locally. The [independent replay](../../../research/reading_transfer/replay.py) recovers both selections from the original images.

Three warm passes used the same 128 questions per view as the [earlier generator comparison](../visual-reading/). Time includes the original question, image decoding, output transfer, spelling and synchronization. The full reader path uses the enrolled optical table and the original point decisions. Each lower limit is the smallest across collections, relative to the generator, in percentage points.

| Image | Reader | Pass, s | Median query, ms | Generator pass, s | Speed ratio | Location lower limit | Spelling lower limit | Both criteria lower limit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | ordinary | 3.883 | 28.41 | 39.039 | 10.05 | -9.38 | -10.94 | -10.94 |
| jpeg | ordinary | 4.052 | 29.32 | 37.173 | 9.17 | -6.64 | -8.59 | -8.59 |
| clean | interaction | 4.681 | 34.00 | 39.039 | 8.34 | -8.59 | -9.77 | -9.77 |
| jpeg | interaction | 3.995 | 26.81 | 37.173 | 9.31 | -7.42 | -9.38 | -9.38 |

Including the writer and camera, the visual system uses 21,156,826 learned parameters compared with 2,127,532,032 for Qwen3-VL-2B-Instruct. The factor of 100.56 concerns learned weights only. The fixed visual lookup alone stores 73,503,584 bytes of features, with 116,875,264 bytes for the bitmap inventory. Neither fit meets the three-point per-collection quality requirement in English. Neither meets the hundredfold time requirement. These measurements apply to extracting answers from news and reviews. They cannot establish quality on independent documents, fluent writing or conversation.
