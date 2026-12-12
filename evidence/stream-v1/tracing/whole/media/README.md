# Distinguishing a rubbing from a line of drawings

A photograph of a bone and a sequence of individual drawings require different crops. The [initial detector](../result.json) proposed at least three signs on 224 of 723 unrelated images. We trained a separate 190-parameter logistic model on 189 image measurements aggregated over the centre, edge and full field at three resolutions. Transparent areas are composited over white. The classifier sees relative frequencies of light and dark pixels, colour spread, local gradient magnitude, Laplacian and spatial variation. It sees no metadata, labels or coordinates at inference.

**The missing examples mattered.** Our [first classifier](plan.md) mistook 364 of 540 sequences of isolated glyphs for whole rubbings. We added 540 such sequences to training and 540 more to calibration with the same solver and objective. This also changed the fitted normalization and the threshold. The new [fit](strips/fit.json) retains 425/442 development rubbings. No development page, tablet or strip exceeded threshold. The [follow-up](strips/plan.md) repeats the earlier test and includes 540 new strips built from 2,025 distinct held drawings disjoint from those on the earlier strips and the training strips.

| Material | Count | [Initial gate](checked.json) | [With strip negatives](strips/result.json) |
|---|---:|---:|---:|
| Heji rubbings | 985 | 984 | 963 |
| Huadong rubbings | 164 | 163 | 162 |
| Other pages and tablets | 723 | 2 | 0 |
| Additional control set including the original strips | 1,217 | 366 | 2 |
| New sequences of signs | 540 | — | 0 |

All entries count **pictures sent to the rubbing detector**. In the original 540 strips the new gate selected none. In the second control set both remaining errors were book pages. There were no tablet errors among 30 earlier and 32 new photographs. The two control sets share 188 rendered pictures. The newer gate rejected 22 genuine rubbings previously retained. The [original score table](result.json) also misclassified two page errors as tablet errors because a group name was reused in the second panel. The [correction](checked.json) uses panel and group, retains every decision, and changes the first panel's qualification only. The original model still fails the combined requirement.

The follow-up took 34.1 seconds for [fitting](strips/fit.json) and 85.4 seconds for the [complete emission pass](strips/freeze.json), on one CPU core with peak group memory below 800 MB and zero swap. The material test alone establishes neither box accuracy nor character reading. The added strips contain real glyphs in synthetic arrangements. The collectors use internal licensed sources. Keep per-image data private.

The two fitting programs are [whole-picture fitting](../../../../../research/train_stream_rubbing_gate.py) and [strip training](../../../../../research/train_stream_series_gate.py). Scores are sealed before a [paired comparison](../../../../../research/grade_stream_series_gate.py). [OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD), [Hanziyuan](https://hanziyuan.net/) and [the historical inventory](../../../heritage/inventory.json) supply the drawings.
