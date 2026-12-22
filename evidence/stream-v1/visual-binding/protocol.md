# Distinguishing the subject of a printed question from the name of a field

[Initial title results](../visual-quotation/titles.json) · [Architecture](../visual-quotation/method.md) · [Images selected in an open edition](../unavailable-forms/protocol.md)

The compact reader chose a sequence of Latin letters on 70 of 128 English requests for Chinese forms. It identified the character on all 128 requests in Chinese. The 70 errors accounted for all 51 complete replies recovered by opening the right page in that collection. A model trained on the same glyphs can try to learn what **kind** of title the question contains separately from deciding **where** to look. A simpler possibility is that a single isolated Han sign explains the entire gain.

## One change

Keep the locator, printing, letter estimates, template matching, page opening, caption network and visible quotation rule fixed. Estimate the *total* probability of each family of intervals before choosing a particular interval. Use a new optical population readout learned from the 49,152 existing teaching pictures and site labels, no evaluation entries. One class consists of single signs estimated as Han, another consists of single or consecutive visible Latin letters with the original permitted additional marks. The spelling test for the second class is unchanged. Feed the chosen interval to the old renderer, including ambiguity or missing-page failures. No query, word, field or language list. No page or database search during title choice. No second guess after an opening.

Give an interval of class k its original Gibbs weight divided by the sum for its class, times the new predicted probability for k. Condition on the classes which have admissible intervals. If neither class is possible retain the original failure. For comparison measure:

1. the original interval choice, including all invalid choices;
2. the largest score among admissible intervals;
3. the largest conditional probability, with total mass split equally between available classes;
4. the uncorrected product of the learned probabilities with the original Gibbs weights;
5. a structural control that takes a unique Han detection, if one exists, and otherwise the original interval.

A structural control is only a measurement. All answers come from the same book with the identical optical row choice. Freeze the learning rule and implementation before fitting. Do not include this correction in an existing release on the basis of an opening score.

## Measurement and decisions

Reproduce the original and further 512 requests each from [visual quotation](../visual-quotation/). Retain all presentations and failures. Use identical complete single questions and both-question credit with the original immutable goals. Record raw title accuracy, changed choices, wrong-to-right and right-to-wrong transitions, by language and presentation. Report intact answer bytes separately. Check every unmodified baseline answer against the earlier release. These are diagnostic follow-ups on known panels.

Primary end point is both correct on the further Chinese-character entries, counting each of the two presentations once. Require a positive 95% lower limit **against the old reader and admissible-only**, at least 32/64 pairs in each presentation, and at most a three percentage point drop against the old reader in the lower confidence limit for both questions in each other panel by collection. Compare with the singleton control and both probability controls. Require a positive lower limit separately before claiming the learned type or replacement rather than multiplication makes a difference. Report ties and a failure of sufficient evidence, even at high accuracy. Resample the 64 entries within each panel and collection together with both pictures and questions, 10,000 percentile draws with PCG64 seed 1200468 in the order original then further, signs then words. Keep the private books and case outputs private.

For external operation repeat the 64-title, two-language, six-stage damaged request set of the [Commons census](../unavailable-forms/). Retain the strongest absent-caption check. Verify the original requests, shapes, refusals, returned drawings and words. Report all available, missing and full outcomes per language, false returns and lost correct answers. Leave the guard's default unchanged. Do not use this same-edition test to select the model or claim broad generalisation. This design precedes any census score.

If the primary decision succeeds, offer the compact reader with the revised title law as an additional choice and test the deployable path. Otherwise release the implementation and failures as an experiment. Also report cost of the update, the full path, peak GPU allocation and board energy, with the optical prefix and inference time separately identified. One serial worker on a 4090 D, at most 94% allocator, one CPU core, up to 16 GiB host RAM and no swap. One hour each for a reset trial and training, two hours per other stage. Retain all bounded failed attempts. A separate [mathematical test](../../../research/formal/) must identify when replacing the family weight can actually change a choice, its exact score cost and what the correction cannot fix.
