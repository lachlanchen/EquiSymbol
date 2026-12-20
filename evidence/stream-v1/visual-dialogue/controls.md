# Did the reply follow both the question and the page?

[Primary comparison](protocol.md) · [Training objective](method.md)

A system can switch fluent answers when a question changes while choosing the wrong fact. A single exact answer also gives no evidence that the other fact on the same page is accessible. Keep both questions on every reading and dictionary family. For each model count the families satisfying each of the following conditions.

1. Both pictured questions receive the right complete answer.
2. In addition, neither question receives the answer to the other question.
3. In addition, replacing the source page removes credit for both original answers.

Compare the third count by family between the three models. Report cases where normalized sets of acceptable answers overlap. Show, across all errors, how often the reply fits the other question, repeats the same image for both turns, fails to stop or cannot be read as text. When a directly typed question is available, record successes and failures in both directions against the pictured question. A typed success is evidence about the interface. It does not fix a pictured answer. A replacement might contain a valid answer too. Loss of original-answer credit measures dependence on that page under this intervention.

These are diagnostics. Keep the main decision and its thresholds unchanged. Use the unchanged outputs only, after every release and the signed primary decision. Keep every primary case. Use the same seed, units and 10,000 paired resamples as in the main study. Reconstruct all main scores and intervals from individual outputs with a second implementation. Report disagreements before any new interpretation. No inference or tuning is part of this analysis. Run on one CPU for at most 20 minutes with 6 GiB host memory and zero swap. Publish aggregates only.
