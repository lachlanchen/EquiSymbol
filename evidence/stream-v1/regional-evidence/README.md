# A visual answer can include the evidence

[Try the reader](#return-the-original-pixels) · [Comparison fixed before training](protocol.md) · [Spatial model](method.md) · [Proof](../../../research/formal/RegionalEvidence.lean) · [Lean check](proof.json) · [Scores](result.json) · [Independent checks](recount.json)

What can you verify from the piece of the picture a model hands back with its answer? On 1,131 VizWiz questions, the number of answers with full credit **and** at least half overlap with the annotated region increased from **469 to 570**. Changing which pixels the reader returns left every word fixed.

In this example the reader answered **53**. The earlier model selected 77 and 76. The new selection includes 53, twice. It still takes the table headings and the question to tell the two entries apart.

Earlier cut | New cut | Original
:---:|:---:|:---:
![Earlier table values](examples/4/paired/region.png) | ![Two occurrences of 53](examples/4/relative_cost/region.png) | [Open both tables](../sightline/article.png)

### What changed

For each patch count the pixels inside the marked region and the pixels outside it. Adding a patch contributes the former to the intersection and the latter to the union. At the best attainable grid overlap, a background pixel therefore costs that fraction of a foreground pixel. We use the fraction **only during training**, computing it separately for every annotated image. The [derivation](method.md) relates excess cross entropy to the resulting loss of overlap. Its bound weakens for small objects.

A network reads the visual backbone once the question has arrived, before spelling the answer. It considers local edges and deviations from the page average. Relative centres and scales the 1,152 scores within each photograph. Pooled uses statistics of the training set. Area learns foreground fraction, Cost uses the weighting above. Both display sites at half probability. Ratio chooses the set maximising the ratio of the estimated masses from Area. After and Paired are [earlier linear readers](../answer-region/). We fixed the network, starting state, order, number of updates and examples for all four new fits.

### What accounts for the gain

Model | Print | New | Repeat | Other | Typed | Product | Both | Miss
---|---:|---:|---:|---:|---:|---:|---:|---:
Paired | 50.18 | 41.33 | 57.55 | 41.46 | 39.24 | 40.09 | 446 | 84
After | 51.78 | 43.50 | 58.69 | 42.21 | 43.15 | 41.43 | 469 | 77
After, ratio | 53.35 | 45.96 | 59.51 | 44.94 | 48.67 | 42.63 | 480 | 1
Pooled Area | 62.57 | 54.25 | 69.51 | 46.31 | 49.50 | 50.37 | 587 | 38
Pooled Area, ratio | 62.80 | 55.47 | 68.91 | 48.11 | 53.54 | 50.42 | 583 | 4
Pooled Cost | 63.31 | 55.44 | 69.87 | 46.63 | 50.27 | 50.86 | 588 | 22
Relative Area | 61.22 | 53.50 | 67.65 | 45.21 | 57.61 | 49.24 | 563 | 22
Relative Area, ratio | 61.08 | 53.64 | 67.27 | 47.71 | 56.67 | 49.17 | 569 | 2
Relative Cost | 61.73 | 54.32 | 67.90 | 45.69 | 57.81 | 49.63 | 570 | 10

Print gives mean intersection over union in per cent. New and Repeat separate 514 and 617 questions by whether we saw an identical question rendering during fitting. Other substitutes another printed question. Typed sends the original as text. The final three columns refer to Print. Product averages overlap times answer credit in per cent. Both counts full credit with overlap at least 0.5. Miss counts zero intersection, including empty selections. The average geometric ceiling is 85.96%.

* Relative Cost passed the six planned checks. It beat After by 9.95 percentage points (95% interval 8.84 to 11.07) and by 10.83 on new renderings (8.98 to 12.74). It improved overlap on 808 images and reduced it on 277. Substituting the question cost 16.04 points (14.56 to 17.55).
* The architecture explains much of this difference. Holding it fixed, Cost gained 0.51 points (0.26 to 0.78) over Relative Area and 0.66 (0.16 to 1.16) over its ratio decoder.
* Our prediction about normalisation failed. On printed questions Pooled Cost led Relative Cost by 1.58 points (0.82 to 2.33). The ordering reversed on typed questions, where Relative Cost led by 7.55 points (6.43 to 8.69).

Intervals use 10,000 paired resamples by photograph. We used an already studied validation set. A separate implementation [checked](recount.json) 30,537 masks and 240 contrasts. The experiment measures agreement with annotations. It cannot establish that the selected pixels caused the answer, that the entire answer is visible in the selection, or that the reader is safe for unattended use.

### Return the original pixels

From a full checkout use the [reading desk setup](../reading-desk/usage.md) through installation of the model. For a sparse checkout substitute `regional-evidence-files.txt` for `reading-desk-files.txt` during installation. Stop the desk before opening a separate instance on the same GPU. From the repository root run

```bash
python -m equisymbol.read_region \
  --page evidence/stream-v1/answer-region/coffee.png \
  --text 'What utensil is next to the cup?' --out /tmp/coffee-area
```

The default uses Relative Cost, rendering the question first. Try `--rule pooled_cost` or send text directly with `--typed`. A question can also arrive via `--glyphs`, `--image` or `--tokens`. Keep a new output directory on each run. Open `answer.png` and inspect the selected pixels in `region.png` when present. A nonempty cut travels in `region.eqg` or in separate strips under `region/` for a large crop. It remains usable even if the reader cannot name a single mark in it.

Question | Answer | Returned cut | Glyph packet
---|---|---|---
What utensil is next to the cup? | spoon | [Image](examples/1/relative_cost/region.png) | [EQG](examples/1/relative_cost/region.eqg)
What color is the inside of the cup? | white | [Image](examples/2/relative_cost/region.png) | [EQG](examples/2/relative_cost/region.eqg)
咖啡杯放在什么颜色的碟子上？ | red | [Image](examples/3/relative_cost/region.png) | [EQG](examples/3/relative_cost/region.eqg)
How many Chinese drawing requests did Convolution get right? | 53 | [Image](examples/4/relative_cost/region.png) | [EQG](examples/4/relative_cost/region.eqg)
In the row Pictures first, what was the adapted cost in ms? | 63.1 | [Image](examples/5/relative_cost/region.png) | [EQG](examples/5/relative_cost/region.eqg)

On the last question the correct cell reads 63.4. The answer and cut both warrant scrutiny. For the first question, replaying the same rendering from glyphs, a picture or token input reproduced the masks and reply. Sending text directly preserved the answer but changed some masks. [All trials](product.json) reuse the [five public questions](../answer-region/examples.md), including Rachel Michetti’s CC0 coffee photograph.

### Cost and attribution

Each readout has 107,585 trainable parameters. The saved state occupies 431,788 bytes for Relative and 441,140 bytes for Pooled, which retains training statistics. [Training](fit.json) took 14 passes over 6,468 questions per readout, 63.1 seconds across four fits on a single RTX 4090 D, with 8.25 GB peak allocation and 10.58 kJ measured for the board. These increments exclude the cost of [recording the observations](../answer-region/record.json) and the [Qwen3-VL-8B reader with Ink weights](../ink-prediction/). The median [additional time](emit.json) to prepare inputs and predict Relative Cost on one CPU core was 4.61 ms over 3,393 readings. [All masks were fixed](seal.json) before scoring.

Questions and annotations come from the [VizWiz answer grounding dataset](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/) by [Chen and colleagues](https://arxiv.org/abs/2202.01993), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We measured area on the original photographic grid. The public examples use different pictures. Private photographs and question records stay local.
