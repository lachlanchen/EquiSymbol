# Can a reader reuse its word vectors?

A compact reader used **46.63 MB** of fixed-width parameters and addresses, down from **68.44 MB** with a separate pretrained vector for each entry. This 31.9% saving met the planned accuracy tolerance on both languages. The evidence for an extra benefit from local stroke features after the camera read the words was inconclusive.

We used the [same camera and questions](../open-reading/) for all fits. The [plan](protocol.md) specified paired 95% intervals over whole article titles, 10,000 resamples per language and one final state per condition. English had 48 titles and Chinese had 128. Each language contributed 128 paragraphs with two questions apiece. We counted normalized exact answers in the original language and kept refusals in the denominator.

| Reader | English print /256 | Chinese print /256 | English both /128 | Chinese both /128 | Typed EN, ZH /256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Shared centres](shared.json) | 201 | 167 | 78 | 59 | 204, 168 |
| [Separate vectors](dense.json) | 197 | 158 | 77 | 52 | 201, 162 |
| [Shared, stroke input zeroed](blind.json) | 201 | 159 | 78 | 49 | 204, 163 |
| Published in PyTorch | 203 | 164 | 79 | 55 | 206, 166 |
| Published in the browser | 202 | 164 | 78 | 55 | 206, 166 |

Shared minus separate on print was +1.56 percentage points in English (−0.39 to +3.78) and +3.52 points in Chinese (−0.39 to +7.42). Both lower limits exceeded −5 points. Removing the 384 local image measurements still left recognized identities, grouping and locations. Against this control the difference was zero in English (−2.22 to +2.03) and +3.13 points in Chinese (−0.39 to +6.64). In English four gains offset four losses. All three new models scored zero in each language after receiving another page. The shared fit scored 3 and 1 on the original targets with the companion question. See the [output seal](choices.json) and [paired results and pixel checks](result.json). Rebuilding the selected ranges verified 113,074 returned glyph positions across the four PyTorch evaluations.

## What changed

For each of 32,768 lexical entries the compact model uses 96 byte addresses to shared four-coordinate centres. It contains 21,739,748 floating parameters and 3,145,728 byte addresses. The separate model contains 34,222,436 floating parameters. We counted two bytes per floating value. This comparison excludes the common camera, atlas and runtime. These are fixed-width estimates, independent of actual network transfer size or peak resident memory.

Training used four passes over the same 95,982 questions and 15,480 updates per fit. We [archived the common start](start.md) before training the compact replica. Its digest differed from the original published fit. Both controls loaded this precise replica state. The separate model then replaced just the lexical vectors with uncompressed pretrained entries. It changes initial approximation and trainable sharing together. The released reader kept its original weights. Its PyTorch and browser boundaries agreed on 511 of the 512 ordinary pictured questions, with one English answer lost in the browser.

| One RTX 4090 D | Elapsed seconds | Whole-board kJ |
| --- | ---: | ---: |
| Shared | 436.4 | 127.6 |
| Separate | 447.5 | 130.5 |
| Shared without stroke input | 437.7 | 128.1 |

These are individual training runs including initialization and terminal checks. They do not establish an energy or speed advantage.

## Which directions can the model learn?

A shared centre must move every assigned vector together. With only a few entries active, most squared gradient in the space of separate entries can point outside that subspace. The [projection study](projection.md) predicted the upper bound and the exact improvement from splitting a group in two. The [Lean proof](../../../research/formal/SharedCenters.lean) and [kernel audit](kernel.json) cover the scalar identities. We checked their sums over coordinates on [16 real training batches](geometry.json). At the final state the mean representable fraction was 0.79%, below the 6.12% bound. A fixed split by key order would add 0.74 percentage points to this projection. There was no additional fit. The projection describes a single gradient in entry space, with the rest of the network held fixed.

The [training and evaluation code](../../../research/shared_centers/) reuses development articles and a multilingual initializer whose exposure is unknown. The intervals reflect article sampling only. They support the registered storage tradeoff on this extractive task. They cannot establish a benefit from the interchange code, a general advantage of images for language, or open-ended answer quality.
