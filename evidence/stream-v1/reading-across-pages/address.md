# What did the reader actually quote?

[Original decisions](protocol.md) · [Printer and camera](inference.md) · [Training comparison](separation.md) · [Original scoring program](../../../research/reading_across_pages/score.py)

This supplementary test follows the comparison of fitted indexes on training data. It precedes the first generation of development replies for either presentation of the collection. It changes no fit, prompt, source, criterion or output. It asks whether the source marks that a reader can return to the user support a correct spelling.

## Three distinct events

Keep all 7,405 development questions and their original 256-question print subset. On each presentation and in each of the five methods count the following events.

1. **Exact** requires equality after the [HotpotQA](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) answer normalization. Use the original decision and independently recover it from the saved response and publisher data.
2. **Located** also requires the source interval covered by the returned marks to spell the same nonempty normalized answer. The interval can appear in either a heading or a body. Every visible mark between its endpoints must be covered. Inspect the source of the returned marks even when the projected spelling is wrong. Separately count cases where the original marks alone recover the answer.
3. **In a supporting sentence** also requires the whole interval to lie inside one of the supplied support sentences. Identify a support sentence by its exact title, which must be unique in the bundle, and its zero-based sentence number. Ambiguous or missing annotations earn no credit on this event. A heading alone never qualifies. For the methods which choose two articles, also count cases where both article identities are correct.

The last condition is deliberately strict. A good answer can occur in a heading or in a sentence other than the one annotated as evidence. This measures the address of a quotation. HotpotQA's official support task evaluates a set of sentences and requires additional predictions. Even a correct article pair and quotation together do not establish that a reader used both texts to infer the answer.

## Recovering the source interval

For direct glyph input use the recorded half-open address and the original one-cell-per-character order, inserting a single space only between two nonempty fields. For a print page independently reconstruct the original page geometry from the registered advances, line breaks, font masks and baselines. Require pixel equality with the actual archived PNG. Intersect the union of the reader's returned rectangles with each compositor mask. As in the [one-page check](../../../research/answer_transfer/printer.py), count a source character if at least half its ink intensity is inside the union. Ignore white characters and empty masks. A virtual separator contributes no ink. Recover the interval from the first to the last covered visible mark. Keep internal spaces. A gap in the visible marks or no visible mark earns no location. Do not use a source spelling to repair anything.

## Comparing the two presentations

First verify both sealed forecasts, their address replay and the first scoring receipt by digest. Rebuild publisher title sets and all exact, word F1, article and joint decisions independently. Compare all original matched presentation transitions. Use paired percentile intervals on linked minus individual and linked minus reading everything for the supporting-sentence event, with 10,000 PCG64 draws of questions with replacement, seed 603004. Report the subset without a complete training question or body match separately. Questions can share articles, so the intervals are descriptive. Report how many of the exact linked answers on the 256 matched digital inputs remain located under print. No supplemental result changes the previous deployment rule.

Keep the address and cover decisions private alongside the original article data. Release aggregate counts, hashes and replay code. Use one CPU thread, up to 10 GiB host memory, no swap and a 90-minute ceiling. Run after the registered evaluation. No additional model calls.
