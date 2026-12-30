# Correction to one diagnostic label

The first score pass ([receipt](first-result.json), SHA-256 `1de6c0dd2221f1063a22505d6a760128b813bb53eced898be398250843bfbb3c`) reported the match between each reading mode and the origin of the input. The [separate check](../../../research/conditional_reading/check.py) stopped at the test for this count on line 129. Its traceback is retained locally, SHA-256 `5bf8d9790621466a09f0ff357c40720229d32481ae21655031b600afcec6408a`.

The 400 pictured questions are from CoQA. The first aggregation assigned this subset the retrieval label because it was called `archive`. The reference choice for CoQA is Motion, as in the original check. In each precision the reader chose Motion 316 times and Joint 84 times. The match count on this subset therefore changes from 84 to 316.

The [aggregation](../../../research/conditional_reading/grade.py) at commit `739d70c0` had SHA-256 `06748ef50bfc0a1522c083438c5ec5b4343e916c42aa856fbb7830b138074807`. A repeat with the corrected label must reproduce the exact sealed per-turn scores, all answer metrics, paired intervals and deployment decision. The 400 repeated questions are outside the decision. The original verifier is unchanged. No model or image is regenerated.
