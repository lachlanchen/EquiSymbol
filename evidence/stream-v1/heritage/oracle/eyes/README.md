# Learning from visual similarity across collections

A model trained on historical drawings located the right family of oracle-bone images in **4,191 of 4,869** queries. The same training without a visual teacher located 4,125. A second pair of runs gained 68 correct matches. Both gains survived the paired comparison. The largest effect came from the examples available at inference. With one image per family instead of up to five, the chosen model lost 794 net matches.

The test concerns matching pictures to editorial categories. Inferring the history or meaning of an inscription is a separate task. In particular, these scores do not establish a reading for an undeciphered sign.

[Source and exclusions](../sources.md) · [Independent source check](../materials.md) · [Learning plan](plan.md) · [Frozen predictions](answers.json) · [Results](result.json) · [Recount](check.json)

## Training with an image teacher

The teacher supplied only relationships among images. The [frozen vision encoder](observations.json) of Qwen3-VL-2B-Instruct viewed the same 249,524 historical training masks as our model. A decaying squared-error term encouraged similar patterns of dot products against *other* identities. It added no trainable weights. The student had 1,387,433 parameters in its eye and 3,093,801 including its original training classifier. No HUST-OBC picture entered either fit. Prior exposure in the external encoder's original training is unknown.

We rejected the first [low-precision extraction](observation-precision.json) before supervision. The minimum cosine against 32 individual passes was 0.91662 despite identical patches. Recomputing in binary32, then storing the cache at lower precision, raised the minimum to 0.999998. The teacher occupied 1,627,828,224 weight bytes for 406,957,056 parameters. Extraction took 42.8 seconds including setup and produced a 1,022,050,400-byte cache. Neither teacher nor cache is loaded by the deployed eye.

Each run used 49,152 updates, 18,874,368 historical presentations and 3,145,728 print controls. The first seed reused the original [unassisted weights](../../open/all.json). The other runs have separate [first guided](guided-1.json), [second unassisted](native-2.json) and [second guided](guided-2.json) records. We matched initialization and example order within each pair. Guided 1 won the specified first-seed validation choice, 4,156 to 4,103 correct among 4,847 eligible queries. The second seed was a replication.

## Two tasks on HUST-OBC

We removed exact repeats and excluded normalized outlines with at least 0.93 foreground Dice overlap against earlier material, including validation. This screen cannot detect all related tracings. Each cell below gives first-choice and top-five hits. The first two columns use the same 4,869 test images in 1,268 categories. The last two use 3,316 of those images with one consistent catalogue name among 12,480 possibilities. These denominators answer different questions.

| Training | One example | Up to five | Dense names | Compact names |
|---|---:|---:|---:|---:|
| Foreground Dice | 412 / 713 | 976 / 1,555 | — | — |
| Unassisted 1 | 3,345 / 4,095 | 4,125 / 4,681 | 3,234 / 3,281 | 3,225 / 3,280 |
| Guided 1 | 3,397 / 4,148 | 4,191 / 4,690 | 3,233 / 3,289 | 3,222 / 3,281 |
| Unassisted 2 | 3,288 / 4,089 | 4,129 / 4,667 | 3,234 / 3,280 | 3,220 / 3,276 |
| Guided 2 | 3,380 / 4,147 | 4,197 / 4,687 | 3,239 / 3,282 | 3,233 / 3,281 |

With up to five examples, supervision gained 262 matches and lost 196 in the first seed, a change of +1.36 percentage points (95% interval +0.46 to +2.29). The second gained 262 and lost 194, +1.40 points (+0.48 to +2.33). Equal-category accuracy changed from 87.73% to 88.50% and from 87.12% to 88.67%. Both dense name comparisons cleared the one-point tolerance, with changes of −0.03 points (−0.42 to +0.37) and +0.15 points (−0.30 to +0.61). These are unadjusted, paired category intervals from 10,000 draws on the same test set.

For Guided 1, five examples beat one by 918 gains to 124 losses (+16.31 points, +14.37 to +18.26). In publisher source order G, H, L, X and Y, first-choice matches were 969/1,164, 1,752/1,860, 517/657, 860/1,091 and 93/97. On the entire unscreened roster the result was 6,685/7,696, including easier repeats.

Among 750 unambiguous images whose editorial name fell outside the training vocabulary, the example route matched 570. The visual teacher's gain there was uncertain at both seeds (+1.07 points, −1.15 to +3.34 and +0.93 points, −1.60 to +3.47). This subset still has catalogue illustrations. The name classifier could never return the missing name.

## What compression costs

The [learned block codes](codes.json) use 399,360 one-byte addresses and 131,072 bytes of learned centroids. A row uses 32 symbols. The orthogonal alphabet makes address recovery exact. Reconstructing the classifier direction from a centroid is approximate. The 530,432-byte table is **only 8.30% of** the 6,389,760-byte binary32 name matrix. That ratio excludes the eye, illustrations, their index, labels and the derived norm cache. Training still used the dense head.

For Guided 1, the compact table changed 38 first choices on the 3,316 supported images. Nine errors became correct and 20 correct names became errors. The loss was 0.33 percentage points (95% interval 0.03 to 0.65). The lower bound for compact minus dense exceeded −1 point for all four fits. Including all 750 unsupported names, the compact score was 3,222/4,066. On the unscreened set with unambiguous names it was 5,327/6,264.

Thresholds were chosen for 95% precision on validation. On test the example route offered 3,782 suggestions, 3,592 correct (94.98%). The compact name route offered 3,257 across the 4,066 unambiguous cases, 3,090 correct (94.87%). It offered 144 names on the 750 unsupported cases. Of 1,024 additional unassigned images, 259 cleared the example cut and 179 cleared the name cut. Neither figure is a count of correct readings. An output must therefore preserve the original sign even above threshold.

## Can a bound eliminate the dense table altogether?

No. The [angular bound](projection.md) reduces the number of possible winners, yet leaves at least 15 in every query. The dense and compact forced answers agreed on 7,382/7,696. No original maximizer was excluded. The [exhaustive check](projection.json) scored every direction on every original query. The [proof](../../../../../research/formal/StreamDirection.lean) concerns real arithmetic. The replay used binary64 with a numerical margin.

| Enclosure | Median survivors | Exact comparisons left | Bytes with dense fallback |
|---|---:|---:|---:|
| Distance | 4,100 | 39,026,763 | 7,020,032 |
| Angular and distance | 3,088.5 | 33,435,708 | 7,020,032 |
| Both with a one-byte cosine | 4,457.5 | 42,055,287 | 6,932,672 |

A compressed table alone trades accuracy for storage. An exact fallback keeps the dense table and saves comparisons at the cost of additional storage. The interactive reader uses the former.

## Read a local drawing

After installing the [verified assets](interface/index.json) from the local research collection, run a one-core comparison with a single ordinary picture, a one-cell HTML sheet or an EQG file. The [source archive](../sources.md), private cache and fitted weights are required. A checkout alone does not supply them.

```bash
python -m radial.match_drawing drawing.png \
  --index 81d5a29e8baddc12b750fdb35277262180357181a5725487ec4b6a25345b35de \
  --pictures-only --eqg --output my-comparison
```

The input, suggested picture and returned answer each have a separate address. A rejected example returns the input as the answer. Omit `--pictures-only` to make a separate name guess. Omit `--eqg` when standalone PNG and HTML are sufficient. This comparison can be used without a language model.

The eye file uses 5,577,180 bytes. The index of 7,066 drawings from 1,564 families uses 3,929,600. The names and their compact directions use 115,038 and 530,432. These assets total 10,152,250 bytes, compared with 16,011,578 for an otherwise identical package with dense directions. The separately required publisher archive occupies another 607,933,810 bytes. The archive is shared and kept in place. Optional EQG conversion also needs the common symbol alphabet. Disk figures exclude software and process memory.

The [replay](interface/replay.json) on a single CPU core recovered the source and returned drawings through the HTML and EQG paths. All 7,696 test and 1,024 unassigned inputs selected the same first example and first name as the GPU, with the same threshold decisions and original example pixels. In each set, one ordered list of five names differed. Three flat controls returned no suggestions. Four distinct examples also passed a fresh command-line check. The initial reader load took 1.35 seconds. The median query with both tasks on the first 64 test images took 12.84 ms (95th percentile 17.35 ms), excluding export and packaging. In the [local editor](../../../page-encoder/writing/browser/marks/), matching and naming are separate, optional actions on one selected cell. The earlier automatic article reader remains the default.
