# What area should a reader return?

[Earlier reader and its errors](../answer-region/) · [Earlier acquisition](../answer-region/edition.json) · [Masks and answers](../answer-region/result.json)

A word can be right for the wrong region. The reader returned 53 for a cell in a table while [its cut](../answer-region/examples/4/region.png) contained 77 and 76. On VizWiz the earlier Paired estimator achieved 50.18% mean overlap with the annotated answer region. After, which used the last observation and local contrast, reached 51.78%. The 514 questions with new renderings were especially difficult. These validation results are already known.

The question here is whether the model can return a better visual fragment alongside **exactly the same words**. A visual answer can be a fragment of an existing page, without a spelling. For each site, learn to predict the cost to the whole region of including or excluding it. Predicting mean ink occupancy and displaying everything over a half answers a different question.

## Proposed change

Use only the 1,152 final query–key scores for each image patch, already measured before the first answer decision. Models can use geometry, local neighbourhoods and the whole page. Compare two training objectives and two normalizations with the same compact architecture, initialization, order, number of updates and training data.

* **Area** uses binary cross entropy against the fraction of original pixels within each patch covered by the annotation.
* **Cost** changes only the weight of the non-target term, multiplying it by the best attainable intersection over union on this patch grid for **this training annotation**. Normalise by total weight on each training photograph. At inference neither a target mask nor an estimated target area is supplied.
* **Pooled** centres and scales each channel with training-set moments. **Relative** centres and divides by its dispersion within the image. This makes offsets shared by all sites irrelevant. It can also remove useful information about image content.

The primary method is Relative Cost with a half threshold. The controls include Relative Area with a half threshold, Relative Area with the best ratio of estimated intersection to estimated union, Pooled Cost and Pooled Area with both Area decoding rules. Compare an additional Area ratio using the existing After probabilities. Retain the stronger previous After and original Paired readers as measured. Require the same source, output resolution and clipping rule for every model. Record all methods before the new reference join. Preserve the original image and glyph answers. There is no retraining of the general writer.

## Evidence

Use all 6,468 retained VizWiz training observations. Use the 1,131 previously studied requests, 1,128 unique validation photographs and the complete **printed** questions for the primary comparison. Use the original scores and original photograph clusters. Keep all missing, empty and incorrect cases. Repeat on typed questions and on the unmatched printed question substitutions. Contrast original versus substituted within each method. Report the 514 new and 617 repeated question renderings, without equating a new rendering with a new concept. On the intact and typed views, report the geometric limit at the measured spatial resolution. It is an oracle using the annotator's mask. If new visual training can be shown to generalize to independent material, measure this separately. No test split or leaderboard entries.

Compute mean per-question intersection over union in original pixels, joint credit (overlap times the existing human answer agreement), and the proportion of requests with full credit and at least half overlap. Include area, empty predictions, failure to intersect, the cost gap to the geometric limit and relative time. Give paired intervals on means by resampling photograph clusters, 10,000 PCG64 draws with seed 1200435 and 95% percentile limits. Report the paired contrasts even if they fail. Independently calculate all primary scores from the original mask bytes using a separate projection and verify the optimum and regret identities.

For promotion as an **optional** spatial reader require the primary model to beat After and both Relative Area alternatives in overlap on the full printed comparison, beat After on new renderings, beat After in joint credit on the full printed comparison, and beat substitution in overlap. Require strictly positive paired lower limits for all six. For an effect of normalization require a positive lower limit against Pooled Cost. Also check whether it loses to After when the question is supplied by spelling. Report this result separately. Use the 256 earlier interventions only in the original study. No new erasure effect follows from a better mask. Preserve the earlier optional controls, their prior decisions and the ordinary free writer. In case of failure retain the new method as an experiment.

## Operation

Fix training schedule and implementation before learning and keep final weights. Record training, inference and checking costs for the new component separately from the original recording and backbone costs. On the public photograph and table from the [previous plan](../answer-region/examples.md), compare every original and new output and the corresponding cuts. Confirm that a saved mask is applied to the actual source and the returned glyph has the selected pixels. No tuning on those examples.

Use one RTX 4090 D, at most 94% allocator ceiling, 20 GiB host memory, one CPU and zero swap for at most two hours per accelerator phase. Allow one core, 8 GiB and no swap for up to two hours per verification stage. No concurrent heavy job. Do not reissue the 4,161 earlier requests or expose private images, masks, replies or individual scores. Cite [Chen and colleagues](https://arxiv.org/abs/2202.01993), the [VizWiz grounding dataset](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/) and its [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Benchmark results cannot establish safety for deployment.
