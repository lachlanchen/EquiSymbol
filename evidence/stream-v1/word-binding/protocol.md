# Can a visual reader answer by choosing the ink itself?

[Cost of the earlier reader](../printed-address/) · [Training the two eyes](../glyph-reentry/protocol.md) · [Data provenance](../printed-address/edition.json)

## A question about a photograph

A visitor sees a directory and asks for the letter beside a destination. The destination and the reply may occupy different lines or have different colours. The [existing reader](../coupled-reading/) can give the wrong location even when a spelling looks plausible. One already loaded query took a median 238 ms through the 8.78-billion-parameter reader and the selection comparison. Its region readout alone took 3.84 ms. Can the original ink answer the question directly without a generative backbone?

Train a model on questions that people asked about actual photographs. Give it the original pixels of the photograph and a **picture of the question**. Its only free action is to choose a region and return that original crop as a glyph packet. Require an answer on every trial. Score the location of the answer directly. A separate reading of the chosen word's spelling is secondary. The reader cannot generate a free explanation. Questions that need information outside the picture or multiple words are outside the primary study.

## What changes

Use the final frozen [TextOCR detector and paired visual encoder](../glyph-reentry/method.md) regardless of how the second look scores. At registration the detector has finished training, the paired encoder is still training, and that study has no held predictions. Neither the old generated string nor its patch scores nor any Qwen states enter the new training or inference. Ground truth word boundaries may supervise training on the original training images only. The matcher has learned with spelling and a regular-simplex loss. Do not supply an OCR transcript to the decision network. Determine word breaks in the pictured question from its pixels. Use the same visual encoder for those marks and the candidate answers.

Each region may draw support from other parts of the picture. For each learned role, allow a site to remain empty or bind to one contextual region. Sum the weights of these alternatives before choosing an answer. This proposal is motivated by [statistical mechanics of site occupancies](https://pmc.ncbi.nlm.nih.gov/articles/PMC3482385/). The sum of Boltzmann weights gives a testable alternative to simply averaging the interaction energies. We make no claim that a biological reader implements the equation.

The full reader has an auxiliary prediction of the frozen visual representation of the correct source word from the remaining evidence. The target must be hidden from this predictor. Use **the same** training roster, examples, detections, schedule and initial weights in four conditions.

* **Binding** marginalises alternative sites and learns the hidden representation.
* **Mean** averages their interaction energies. This is the primary architecture control.
* **Selection** marginalises the sites but omits the hidden prediction loss.
* **Shuffle** changes the target of the hidden prediction to another training example while retaining the location supervision.

A separate, question-blind reader of salience learns from the same training boxes. Compare with the first detector peak and the largest visible word among the ten strongest peaks. Freeze weights once, without intermediate selection. Publish exact computation, budgets, numerical proofs and timing procedure before fitting.

## Population

Use the original [TextVQA and TextOCR editions](../printed-address/edition.json) and the same training selection rule. Revisit all 11,129 eligible training questions before the previous subsampling. Exclude any held photograph by both ID and decoded pixels. Train on every remaining question, even if detection misses it. Require at least 9,000 questions. Keep all training examples and private data private. Count any overlaps in question wording, answer names and training photo omissions. No hard-coded question types, template corpus, supplied answer strings at inference or prompts to a pretrained language model.

Use all 1,584 original development questions on 1,349 photographs. The word is a proxy defined by agreement of at least six of ten human answers and a unique matching annotated word on that photograph. These aggregates and the earlier predictions are known. Do not call this an untouched test. Include the same 1,159 narrow, 608 short and 159 same-photo pairs. Use two interventions per question, one retaining the picture but using the registered exchanged question and one erasing the question. Require geometry and source-pixel checks on the full ledger before reference joins. Compare also against the earlier 8B patch classifier and its more accurate median-edge readout. Hold their previously archived results fixed. Evaluate all original public examples without replacing questions. Preserve all failures.

## Criteria

The primary outcome is an original crop covering at least half its union with the annotated rectangle. Use paired 95% percentile intervals, resampling photographs with replacement 10,000 times (PCG64, 1200448, first-occurrence order). Report absolute counts, gains, losses, mean overlap, proposal ceiling, answer spelling with natural end, both criteria and overlap on training-unseen words. Report paired questions where both target locations are found and where both are reversed. A role for the question requires strictly positive lower limits on location over both erased and exchanged inputs and the learned blind reader, and more correct than reversed pairs. A gain from marginalisation needs a positive lower limit over Mean. A gain from predicting missing ink needs positive lower limits over both Selection and Shuffle. Neither intervention is necessary to keep a working visual reader available. Carry forward the registered Binding model only when the question criterion passes and it also beats the strongest detector peak by the same lower-limit test. Otherwise preserve it as a measured experiment. Do not install the best score after inspection.

For efficiency report all parameters including both eyes and any unused training-only heads separately, cold loading, one new picture per request and another question on a previously opened picture. Use a common timing boundary and present the old joint execution with other readouts as a descriptive comparison only. A parameter advantage of 100 requires every deployed neural value in fewer than 1/100 as many parameter positions as the 8B visual reader and its primary address head. Equivalent location accuracy requires a lower limit above minus three points relative to that stronger location baseline. Never substitute speed, number of parameters or spelling for a missing quality result.

Use one 4090 D at up to 94% of its allocator, one CPU core, 20 GiB host memory and no swap for GPU work, 16 GiB and one CPU for source and scoring. Up to four hours per GPU stage and two hours per host stage. No simultaneous model owners.

## Background

[TextVQA](https://arxiv.org/abs/1904.08920) and [TextOCR](https://arxiv.org/abs/2105.05486) provide questions, references and text regions. [M4C](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hu_Iterative_Answer_Prediction_With_Pointer-Augmented_Multimodal_Transformers_for_TextVQA_CVPR_2020_paper.pdf) allows copying from OCR, and [spatially aware transformers](https://arxiv.org/abs/2007.12146) make spatial relationships explicit. [I-JEPA](https://arxiv.org/abs/2301.08243) predicts representations at unobserved sites. Here a question and a response can both be made of visual regions. We test a supervised prediction of a hidden response representation and the effect of resolving an ambiguous cue by summing over possible sites.
