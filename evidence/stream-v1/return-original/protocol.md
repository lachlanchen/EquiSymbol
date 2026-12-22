# When is a second look at the original worth taking?

[Source photographs and score](../bilingual-evidence/edition.md) · [Trained field](../conditional-ink/) · [Deployed reader](../answer-scene/) · [Observed failure](../answer-scene/browser/screen-mercer.png)

A reader asked about the first English word on a street sign wrote MERCER and returned the neighbouring word STREET. A sign reading B1 came back without its digit. On the full bilingual set the best tested combination returned 2,562 exact completed answers in the right place, leaving 974 exact answers with inadequate locations. Adding a detailed comparison of the actual strokes at very few locations might repair a substantial fraction of those errors. A competing possibility is that the comparator favours the clearest appearance of a wrong name.

## What changes

Keep the first reader, all written answers and stop decisions, proposal geometry and initial scores. Add one trainable visual comparison of a candidate crop with the anonymous **written answer**. This operation sees neither the answer text nor token IDs, the source question nor a language label. Treat its contribution as a bounded log likelihood ratio. Every possible region competes. Prove in Lean when an individual region can be left unread even if every unobserved comparison turns out as favourably as possible. Test the actual rounded algorithm. No top-k truncation is allowed.

Use the existing EST-VQA training material. Learn on original annotated regions and their printed answers, including photographed and printed Chinese and English answers. Require distinct source photos across train and test exactly as in the prior training projection. Compare five conditions on all 4,525 previously evaluated requests.

* Initial. The earlier single-scene answer, location map and scene evidence.
* Original. Add the bounded score of the new high-resolution comparison. This is the primary intervention.
* Reduced. Repeat the same operation with evidence pixels taken only from the long-side-640 view. Preserve every original coordinate and return the original photo pixels.
* Frozen. Repeat on the original pixels using the existing TextOCR-based word matcher before bilingual learning.
* Exchanged. Keep the original answer in the first pass. Replace only the second-pass answer glyphs with the existing cyclic donor's on a different photo in the same language.

Use the first natural proposal index in ties. An empty comparison strip has no effect. Prove a sharp condition for a single unseen region with an earlier tie index as well as a sufficient condition for an entire suffix. Include the conjugate case when the cue could be less likely at the right place. The measured ceiling uses the finite score range of the actual transform. The mathematical result must distinguish the model's optimum from real agreement with a person.

## Decision

Before any new scoring, freeze the returned coordinates and SHA-256 addresses of their original RGB and RGBA pixels on the complete cohort. Reproduce the previous selection and validate alignment with all previous observations. Use the previous published normalization, quadrilateral, half-hull test, and combined language and location credit. Re-evaluate the joint event of **literal complete answer and correct area** including all empty or stopped-short requests. The primary endpoint is this joint rate. Give hit rates and combined credit too. Compute paired percentile intervals by resampling entire decoded photographs, with replacement and retaining every question of each selected image. Make 10,000 draws in original first-appearance order with PCG64 seeds 1200474, 1200475, 1200476 for all, English and Chinese. Use the question-weighted rate in each draw.

Recommend the new path only when the paired lower 95% joint limits over Initial and Exchanged are both positive in each language and the observed overall combined credit is not lower. Require the same lower limits over Frozen for a training benefit, and over Reduced to claim a benefit from the extra resolution. Report all results. No readjustment by language. Keep previous releases unchanged. This is a follow-up on an inspected test collection. Neither the reader nor the intervention was selected on a new external test. Additional calibration and domain transfer are separate studies.

## Execution

Fix the loader, fitted parameters, optimiser, score and arithmetic in a method note before fitting. One primary fit after a disposable preflight. Use one RTX 4090 D, at most 94% accelerator allocation, 20 GiB RAM, one CPU and zero swap. Allow one hour for a preflight, four hours each for training and for producing the five conditions. CPU preparation, audit and scoring each have one CPU, 12 GiB RAM, zero swap and two hours. Keep proposals, answers, photos, crops and per-case numerical records of the benchmark private.

Check the first 16 different photos in each language by dense expansion of all eligible sites for every new score. Time this separately. Break out the number of site scores, crop comparisons and the cost of the original observation. Archive the entire rule on the same 24 published demonstration requests including known failures. Compare directly with the command-line reader. The public images have already been examined and give no estimate of generalisation.

The design draws on [where people obtain detail during reading](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584020/), [competition for occupancy](https://courses.cs.duke.edu/spring13/compsci662/pdf/bintu.2005a.pdf) and [visual similarity for scene text retrieval](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Scene_Text_Retrieval_via_Joint_Text_Detection_and_Similarity_Learning_CVPR_2021_paper.pdf). We test computational consequences. We make no inference about a human or molecular mechanism from a successful search.
