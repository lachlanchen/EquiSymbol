# A smaller correction for illustrated answers

A correction with 8,065 extra weights preserved 1,758 of the full layer’s 1,761 strict successes in 2,048 requests with an intact reference page. It missed one picture sequence and two further replies. The original writer passed 1,353. All [22 criteria](result.json) for the smaller correction passed. Three lost citations on an earlier lookup task matter when choosing which version to use.

## What changed

The writer has 54,752,710 weights before either correction. At a second emission, the [full method](../../) uses an independent pointer. The [four-dimensional variant](../) adds a factorized correction to the writer’s own scores and keeps the full pointer’s gate. Here the [budget](protocol.md) allows twelve dimensions. The added parameter count falls from 82,305 to 385 + (384 + 256) × 12 = 8,065. That is 10.2× smaller for this layer. Including the writer, the change is from 54,835,015 to 54,760,775 weights, about 0.14%. Both also need the visual front end and other assets. The original pointer still runs.

The weighted matrix approximation retained 99.23% of the measured energy. [Calibration](calibration.json) checks the initial solution. Distillation followed the same three passes over 129,440 examples as the narrower correction. The [fit](fit.json) took 193.2 s on one RTX 4090 D with a peak allocation of 1.33 GB. Its board counter spanned 54.17 kJ over the measured interval. An [empty collection attempt](recovery.md) preceded the [complete emission archive](freeze.json).

## What was tested

The [512 families](panel.json) come after the previous study’s families in the same ordering. For each family, each of two languages asks for the same two pictures in each order. In 228 families both requested pictures were new to the illustrated training collection. Other materials in 294 families were present during fitting. The earlier lookup panel requires finding a page first. Each cell below has 1,024 trials. A strict reply starts with the right character, gives an accepted pronunciation, contains the two original pictures in order, has valid visible marks and ends naturally. The citation rule accepts the name elsewhere and requires a matching numbered quotation. It checks support on the page. Assessing the explanation itself requires a separate evaluation.

| Added method | Strict dev | Strict test | Cited dev | Cited test | Strict lookup | Cited lookup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 655 | 698 | 663 | 717 | 513 | 542 |
| Full | 873 | 888 | 873 | 889 | 867 | 863 |
| Four, distilled | 873 | 886 | 865 | 874 | 867 | 852 |
| Twelve, initial | 872 | 886 | 872 | 888 | 865 | 862 |
| Twelve, distilled | 872 | 886 | 872 | 887 | 867 | 860 |

On development the candidate gained 218 strict replies and lost one against the original. On test it gained 188 and lost none. The 95% paired family intervals for the differences were [+17.19, +25.20] and [+14.75, +22.17] percentage points. Against full the differences were −1 and −2 replies, with intervals [−0.29, 0] and [−0.59, 0] points. The first lost strict replies have within-cohort indices 720 and 482. English and Chinese strict scores were 459 and 413 on development, 465 and 421 on test, out of 512 each. For families with both images new the counts were 377/452 and 393/460. For families outside training they were 378/448 and 362/424.

| When the pictures were replaced | Strict dev | Strict test | Cited dev | Cited test | Pictures dev | Pictures test |
|---|---:|---:|---:|---:|---:|---:|
| Original | 653 | 703 | 661 | 721 | 873 | 897 |
| Full | 870 | 892 | 870 | 893 | 873 | 897 |
| Four, distilled | 870 | 888 | 863 | 874 | 873 | 896 |
| Twelve, initial | 870 | 889 | 870 | 890 | 873 | 897 |
| Twelve, distilled | 870 | 889 | 870 | 889 | 873 | 897 |

The picture-order requirement held when the pages changed. A secondary comparison was less favorable. The candidate lost four cited replies on substituted test pages against full, with a lower limit of −1.07 points. Applying the intact-page citation criterion here would have failed it. In the earlier lookup, both versions produced 871 complete replies, but the candidate lost three citations, starting at index 413. The initial twelve-dimensional projection also performed well. Distillation gained two strict replies on lookup while losing two citations there. These numbers give little reason to attribute the intact-page benefit to distillation alone.

The [reading specification](interpretation.json), [grades](grades.jsonl.gz), [paired results](result.json) and [independent recount](recount.json) cover 5,120 drafts and five methods, two readbacks per method, 51,200 grades and 320 intervals. Each interval uses 10,000 resamples of families. [Historical replay](repeat.json) found changed first-step pixels in three original drafts at indices 116, 1014 and 1015. The earlier full and four-dimensional drawings repeated exactly. The actions and stops agreed for all three methods. The present scores use the newly emitted drawings.

## Using the compact correction

The [one-core replay](serving.json) matched all actions, stops and output pixels for the first 64 lookup questions under all five methods. Against the full pointer, distilled twelve selected 636 of the same 638 positions. One changed address retained identical ink and one changed the drawing. Across three alternating passes of 64 requests, median time was 64.21 s with the full layer and 63.45 s with the smaller one. The first English and Chinese command-line calls took 2.84 and 3.04 s for full, 2.72 and 2.81 s for distilled twelve. The small timing differences do not establish faster inference. Both processes reached about 938 MiB peak resident memory. The two observed code and asset bundles including the dictionary had 566,906,398 and 566,611,257 bytes.

From the repository root, supply a visual question and the local writer and page collection. The [32,556-byte update](../../../../../../../../../models/glyph-stream/access/residual.safetensors) contains just the two factors and gate. The result keeps the original draft, returned pictures, stops, optional projection and page addresses. The full correction remains available for higher citation retention.

```sh
python -m equisymbol.edition --question-stream question.html \
  --writer "$HOME/Downloads/EquiSymbol-Writer" \
  --dictionary "$HOME/Downloads/EquiSymbol-Dictionary" \
  --emission models/glyph-stream/access/residual.safetensors \
  --emission-sha256 4b2c070d0d0733d73c2418f5bc3f19832f9c1a3ca524411ffabb121f13fc50f8 \
  --output reading
```

