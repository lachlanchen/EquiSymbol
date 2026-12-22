# Which question can this page answer?

[Failure on a Chinese bus notice](../unbound-ink/) · [Earlier course](../quote-or-silence/) · [Visual boundaries](../interval-fibres/)

The reader found both the stop and the departure time. When asked about the fare it returned the word *weekend*. On Chinese M2QA it kept 1,072 of 1,108 correct locations but declined only 230 of 1,784 unsupported questions. At a common threshold of zero, the score for the chosen run alone gave a stronger 46.38% balanced score. Preserve that comparison. All earlier development and transfer scores are known.

## Data and treatment

Before collecting a single new model response we counted passages in the original 83,148 training items with at least one answerable and one unsupported question. There were 5,781 English and 18 Chinese passages. After excluding questions already seen in the 335,002-item visual location course, 4,160 and 18 remained. This motivates a test of learning from paired questions read in two scripts. It does not establish why the Chinese results were worse.

Use the latter, separated training population. Add the corresponding Chinese texts from [real-jiakai's machine translation and review of SQuAD 2.0](https://huggingface.co/datasets/real-jiakai/chinese-squadv2/tree/5ba5df5f19fe63b5a779a17494b51d6a92c4f54b), training split only, CC BY-SA 4.0. Use the original publisher ID. Require exactly matching English passage and question, the original polarity and an exact Chinese answer substring of at most 96 marks when present. Require one training target at most, nonempty fields and at most 960 marks. Do not impute corrections. Remove translated questions or passages with normalized matches to the original calibration, main evaluation, supplemental answerable or M2QA input fields. Check the earlier location training questions as well. Count collisions and changes to the apparent paragraph identity. Keep natural Chinese separately. Check actual optical identities against the fixed visual vocabulary. Give the reader no translation indicator, language tag, article identity, character codes or target markers.

For each English paragraph, take distinct question IDs with opposing labels whose Chinese forms also share an identical passage. Use each English observation at most once per traversal. Fix the matches by hash before fitting. Include all remaining supported and unsupported singletons and pairs without a translation as ordinary independent observations. Report the treatment as unqualified if fewer than 1,000 distinct passages admit matched pairs. Do not change the pairing rule in response to the count.

## Three training conditions

Keep the question reader, proposal, physical boundaries and free spelling fixed at the 24-layer Conserve checkpoint. Learn a small shared classifier from visual run states, the question and the proposed region. Return two scores. The first estimates whether the page contains an answer. The second estimates whether the selected marks are the answer given that it is present. Train the second only where an answer exists. This makes the decisions distinct even when the proposed quotation is wrong.

* **Natural** reads the original separated training items alone.
* **Parallel** adds the aligned Chinese readings.
* **Matched** receives the same data in the same order as Parallel. It also learns the order of evidence across opposite questions on the same page, in both languages. The paired term conditions on one answer being present. A common offset in log evidence on a page cancels. It cannot determine an absolute threshold. A teacher-free comparison of the two conditional probabilities penalizes disagreement across the two printed editions.

The prespecified comparison of the extra term is Matched minus Parallel. The corpus comparison is Parallel minus Natural. The first term includes both paired learning and consistency. It cannot separate those contributions. Publish the full objective and architecture before any optimisation. Use terminal parameters, one seed and the same number of shuffled traversals in all conditions. Keep the number of distinct questions, updates, instances and cost of each condition separate. Translated material may introduce error and is never independent evidence.

## Questions and decisions

For the primary rule take the natural log ratio of predicted hit probability to absence probability, compared to **zero**. Use equality in favour of release. Also preserve the visual-group calibration rule with the original 658 requests, the yes/no decision at zero using only the first score and unconditional release. The original compact product, Transport and the zero-threshold original owner evidence are comparison rules. Keep all conditions even on failure. An unobservable page does not count as a correct refusal.

Use exactly the existing 25,078 readings, including both printings of SQuAD and DuReader, every admitted Chinese M2QA item and both supplemental answerable checks. Require every location, issued spelling, stop and original quotation to agree with Conserve before grading. Assess balanced accuracy as the mean of exact-location incidence for answerable questions and refusal rate for unsupported questions. Keep the paired endpoint, where one page must serve both kinds of question, by original pairing. Count correct locations lost, unsupported questions released, and answers in the prior overlap strata. Use the same cluster bootstrap as the [earlier test](../unbound-ink/protocol.md), 10,000 paired draws.

For either learning comparison require a positive lower 95% limit on pooled M2QA balanced accuracy, an increase in paired successes there and lower limits above −3 percentage points in each print of the two primary development collections. For recommending Matched as a quality option require a positive lower limit over the compact reader and Transport on M2QA, over the compact reader in English and above −3 points against the compact reader in DuReader. Require retention of at least 90% of unfiltered correct locations in every main and supplemental condition and refusal of at least 20% of unsupported items per main condition. Report differences against the stronger original zero rule whether they win or lose. A finding about classification does not imply better visual location on answerable questions.

Repeat the same 512 warm single-request clocks, comparing against the authenticated earlier 8B replies and times. Time one decision network with the whole camera, proposal and glyph outputs. Reapply the earlier speed and quality tests. Check the four authored notices with all six input paths, including actual pictures. Keep the existing readers unchanged. Use no evaluation references for teaching or model selection. An improvement on these reused panels needs fresh confirmation before a general recommendation.

## Execution

One 4090 D up to 94% of device memory, one CPU, at most 20 GiB host RAM, zero swap. At most two hours for preparation and per evaluation stage, four hours per fit, no parallel heavy work. Keep source texts, input marks, individual replies and research weights private. Publish code, hashes and aggregate evidence. The language scaffold was trained on SQuAD and other data with incompletely known overlap.

[The SQuAD 2.0 benchmark](https://arxiv.org/abs/1806.03822) supplies adversarial unsupported questions. [Conditional logistic likelihood](https://support.sas.com/documentation/cdl/en/statug/68162/HTML/default/statug_logistic_details50.htm) is the statistical basis for the matched comparison. The same normalisation appears in a system with two possible binding sites and exactly one occupied. This motivates a checkable objective. It makes no assertion about the mechanism used by human readers.
