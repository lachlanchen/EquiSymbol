# Learning to predict words hidden in print

[Objective and decision rule](protocol.md) · [What the cyclic control measures](theory.md) · [Frozen questions](requests.json) · [Training recount](training.json)

Each of three students made four passes over 335,002 questions from eight collections. The paired loss used 45,842 question pairs in each pass. Every model also practised drawing from the same book windows, with 24,093,036 hidden and 4,015,554 visible positions over the run. Each run finished all 41,908 scheduled updates on one RTX 4090 D.

[Target construction](targets.json) took 353.8 seconds. A fixed multilingual text model supplied hidden representations for 328,674 training questions. The other 6,328 still contributed to the ordinary reading objective. Across four passes the auxiliary task concealed 15,642,772 units of the teacher's vocabulary spanning 48,445,557 printed positions. Next and Aligned saw the same visible marks. Next rotated the missing representations within a question. Aligned predicted the one attached to each covered position. Direct had no hidden-word objective. The final reader used neither the instructor nor the auxiliary output layer.

## Fourth pass over the training questions

| Reader | Located of 335,002 | Both of 45,842 | Mean log loss | Cosine | Run (s) | Device peak (GiB) | Board (kJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct](direct.json) | 269,290 | 35,986 | 0.7421 | — | 1023.9 | 6.97 | 293.2 |
| [Next](next.json) | 268,322 | 35,733 | 0.7533 | 0.4930 | 1587.3 | 10.87 | 461.7 |
| [Aligned](aligned.json) | 268,459 | 35,707 | 0.7477 | 0.5301 | 1588.3 | 10.87 | 462.7 |

Counts, loss and cosine describe the fourth pass as weights changed. Location means an interval accepted by the question's training labels. Cosine measures agreement with that model's assigned targets on eligible questions. Time and peak allocated device memory cover all four passes. The cumulative energy counter covers the entire board during the measured training interval. It excludes separate preparation and evaluation.

The [independent recount](../../../research/context_words/verify_training.py) checked the visit totals, saved tensors, optimizer recovery state and common training conditions. Training scores cannot determine a preferred reader. The [separate evaluation](fresh.md) uses two new prints of each passage and requires the reader to locate both answers. The drawing test uses positions excluded from practice.
