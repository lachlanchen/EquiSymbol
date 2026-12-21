# Which occurrence is the subject of a question?

[Observed error on 日](../reading-desk/examples/sun-forms.png) · [Source protocol](sources.md) · [Reviewed titles](qualification.md) · [Previous readers](../visible-subject/)

The visual reader once recognised 到 without error and opened its entry. The question asked for the history of 日. Recognition was correct at the wrong place. Here the unit of learning is **the role of a patch relative to the rest of the question**. Keep the optical alphabet and its uncertainty rule fixed. Change which patch reaches it.

## Proposed mechanism

Supply one image of a question. Train a network to look for context that specifies a role and then recover the addressed ink. No OCR text, book availability, identity or candidate locations enter this network. A high-resolution path estimates the location within a character. A second path exchanges information across the whole image to distinguish a named subject from a reference to something else. Its representation has to survive changing the occupants of those roles. See [I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) for prediction in representation space. The target here is a supervised spatial response to a change in the picture.

Compose sets of four training pictures. For single-subject requests move through four possible spellings at one address. For two named characters keep the pair and either switch their order, switch which place the wording requests, or do both. The correct spot changes only under the second intervention. Each question appears alone at inference. A biological motivation is the separation of fine spatial sampling and contextual selection. No retinal circuit is inferred.

Fit three readers from random initialisation. All see the same image batches, random shifts, targets and number of updates.

* **Local** uses the original convolutional PointNet architecture and loss on the new data.
* **Global** adds page attention and keeps individual training losses.
* **Group** starts from the same weights as Global and also pays a smooth approximation to the hardest location loss within each set of four. It is the primary model. This is a within-example intervention inspired by [group risk](https://arxiv.org/abs/1911.08731). The fitted objective and the test of four correct decisions are distinct.

Run the earlier Point and Previous optical weights unchanged. Each reader predicts a location or absence on a single raster and uses the same full-font optical matcher at the predicted point. No rescue by a language model or list of possible subjects. Evaluate a first- and last-Han heuristic with privileged access to each transcription on the natural panel. A character present but ambiguous in the fixed matcher can still incur an error.

## Populations fixed before fitting

1. **Original questions.** Use all renderable requests in the [583 selections](qualification.json). Compose one standard sans-serif picture and one serif picture with fixed mild damage. If either is unsupported, report the reason. Do not shorten or rewrite any title. Require an exact character in both readings. Report results by source, role category, individual rendering, number of Han characters, and whether the first Han character is a distractor. The reviewer has seen the titles. Training language may resemble these requests. Exclude every selected text, space-normalised text, target in the varied role and exact image from the new training material. Compare with the first-Han heuristic even where it is correct by construction.
2. **Change of role.** Take the same 128 present and absent character pairs as the previous optical study. In each language give each pair two new requests referring to the first and second place and repeat them with occupants swapped, for 1,024 single pictures. Use fixed, separately authored wording and styles, independent of model outputs. Keep cases with ambiguous shape readings. Each set of four must recover both correct names under both orders. Also measure assignment to the other place, which can be correct on all four only under the opposite reading. [Winoground](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) motivates asking for all decisions of a crossed comparison. Here the output comes from a selected place in the same image.
3. **Retention.** Read the original 1,024 single-subject questions again with identical pixels. Score name recovery across all 1,024, also by language and availability. Preserve the previously published systems, their direction and manuscript results. Report overlaps with training and with the two earlier target sets. Do not select an intermediate model after scoring.

For all three panels keep actual cuts as visual glyphs, verified against the selected original pixels. Freeze all predictions and stops from all five readers jointly before a numerical join to the references. No public release of private questions, per-question identifiers, answers, cuts, or names from the natural panel. An exact subject is a prerequisite for a correct lookup. It does not answer the question.

## Decisions

For each comparison use 10,000 paired percentile resamples with PCG64 seed 1200437, grouping all appearances of one target on the natural panel and all variants of one present/absent pair on the other panels. Denominators count questions or sets as defined above. Use 95% intervals. Show group sizes. Any source with fewer than 16 subjects is descriptive. The multi-Han and non-first results remain visible regardless of the primary outcome.

Require positive lower limits for Group minus each of Point and Previous on natural both-print accuracy, on all-four success in English and Chinese separately, and on all-four correctness versus the reversed key in each language. Require lower limits above −0.02 against each optical control on aggregate single-subject retention. All must hold to promote Group as an optional optical reader. Keep the established general model unchanged. For a separate claim about the Group objective require positive lower limits over Global in both four-question comparisons, and no clear loss on natural and retention accuracy. Test the page interaction in the same way for Global over Local. If the primary test fails retain the existing service and report which condition failed. Do not substitute a winning secondary arm.

## Resources

Use 12,288 sets of training pictures, split evenly between one and two subjects and English and Chinese, with varied surrounding language, and 12 complete passes per model. Set the schedule, architecture and seed in code before fitting. Preserve terminal weights. Run one heavy stage at a time, with one CPU core and zero swap. Cap CPU stages at 8 GiB and three hours each and accelerator stages at 20 GiB host, one 4090 D with 94% allocator limit and four hours each. Report realised costs, model sizes and the cost of the optical alphabet. Compare warm times through the crop and identification on the same hardware separately from generation. No matched-speed claim from parameter ratios.
