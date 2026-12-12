# When the question changes, does the selected evidence change?

An input can exceed the 1,024 symbols available to the language model. For a document and a question the [window selector](../../../../radial/stream_structure.py) predicts a probability distribution over 64-symbol blocks. It keeps a contiguous region of up to 640 symbols with the largest estimated mass. It receives the recognized stream and the question, including line breaks. It receives no page label, answer, document boundary or relevance score. The complete input stays available to the caller.

## Why train on pairs?

In the [first test of structure](../structure/result.json), the selector retained 345 answers out of 579 with the intended question and 335 with a different question. An early line is often useful regardless of the question. To reduce that dependence, the same 7,008-parameter predictor was trained on 8,192 original single-page examples, 8,192 multi-document packets and two questions for each of 1,455 constructed pairs. Each pair puts two unrelated passages together, so the same input must yield different probability distributions for the two questions. The [training run](fit.json) used all 19,294 examples for ten epochs. It took 361.7 CPU seconds including feature preparation. [Weights](../../../../models/glyph-stream/packet.safetensors) occupy 29,512 bytes.

| Evaluation | Questions | First | Weighted lexical | Earlier neural | Structure | New | New with other question |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chinese web, held for this predictor | 2,048 | 987 | 782 | 871 | 1,121 | **1,141** | 1,022 |
| ↳ Zhidao | 1,614 | 735 | 645 | 722 | 870 | 890 | 797 |
| ↳ Search | 434 | 252 | 137 | 149 | 251 | 251 | 225 |
| Earlier Chinese web packets | 579 | 297 | 212 | 237 | 345 | 348 | 299 |
| Earlier Chinese single pages | 140 | 78 | 74 | 82 | 105 | 104 | 92 |
| Earlier English single pages | 768 | 88 | 566 | 676 | 674 | 681 | 68 |

A hit means that the selected region contains the *annotated occurrence* of the complete original answer. On the new Chinese web panel the gain was 7.52 percentage points over the first window (paired 95% interval 5.91 to 9.18) and 5.81 points over an unrelated question (3.86 to 7.76). The two web collections differ. The first window retains one more answer than the model on Search. Median selection time on the combined panel was 5.39 ms on one CPU thread, after tokenization. Among 1,836 cases without the entire normalized question in the document, the model retained 1,024 answers, compared with 916 for an unrelated question and 874 for the first window. That subset is exploratory.

## How easy is the paired test?

The model chose both correct halves independently on 338 of 354 constructed sheets. Comparing the two possible joint assignments gave all 354 correct. This last result has a simple explanation. A retrospective count of common normalized character bigrams alone gives the right assignment on 353 and a tie on one. The test checks whether the question can select a passage when two unrelated subjects share the page. Its high score gives little evidence of deeper reasoning. In free window selection, 690 of 708 answers were retained with the matching question and 250 with the other question.

The [registration](../../packet-focus-plan.md) uses paired resampling over question families or over whole sheets, 10,000 draws. The supplemental cohorts come from the training split of DuReader. Short passages from these families are used separately in instruction training. This disqualifies them as independent answer-generation tests for that model. A result about the selector applies only to the supplied input stream. Image recognition and answer generation remain separate sources of error.

[Sample counts](samples.json) · [Frozen choices](windows.json) · [Results and qualification](result.json) · [Independent report](recount.json) · [Recount code](../../../../research/verify_stream_packet.py)

The independent calculation verifies 58,122 original and 22,674 new window measurements, the sampling units, 146 paired contrasts, both sides of each constructed sheet and the full held matrices. It distributes each block's probability over individual symbols before recomputing the region assignments. No model is loaded. Private web wording stays outside the repository.
