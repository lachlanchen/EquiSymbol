# Matching the accepted spans to each question

[Plan](fresh.md) · [Selections](selection.json) · [Question index check](../../../research/score_paired_pages.py) · [Earlier correction](../reading-confirmation/scoring.md)

The first article has two questions. Each has its own set of accepted intervals. Page reachability needs both sets, but the comparison of a returned interval and its spelling must use the answers to the corresponding question.

After both models had finished, the initial analysis stopped on the first article. The driver imported the earlier version of the evaluator that supplied both sets to this last comparison. No grades were saved. The process used 72.282 CPU seconds, 799,690,752 peak bytes and zero swap. The trace has SHA-256 `30343042c1ea69cdefdbf8f9241dd7f413e5fbbee351ab9c6ceace2c70bde78c`.

The driver and the original evaluator remain part of the registered sources. The command below uses the existing [per-question evaluator](../../../research/reading_confirmation/questions.py). Before opening the answer records, the command verifies the driver, the evaluator and the three-byte difference `[j]` at the call selecting a question's accepted spans. The [unit test](../../../research/reading_confirmation/test_questions.py) checks a question with multiple accepted spans and a second question with a single distinct answer. The visual phrase comparison imports the same per-question evaluator directly.

Use the two original prediction digests with the data present. No image, answer, selection, interval definition or bootstrap draw is replaced.

```sh
python -m research.score_paired_pages \
  bdf1600b6aa2cd6cb3f6844e2960d55f0fe46e28470abc52f4a4d2829732755d \
  522a76279896953c96d2113bb7401a1ba8154c119bfc24fca3b438dbca3fabea
```
