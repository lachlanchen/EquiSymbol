# Can the reader find its own evidence among five pages?

In the [first book comparison](../reading-shelf/) the pictured encoder located the intended page much more often among five candidates than at the first address. Reading the correct page worked far better than guessing from another. Use the existing visual answer model to evaluate the relevance of each candidate before it writes anything. This is a separate prospective comparison on the two registered rosters below. It changes no previous decision or endpoint.

## Sources

Take all 72 questions from [nine books](../reading-paths/protocol.md), question commitment `a88b22a2322f1e8c7821953a3037c3f140085e4d8649b45d6fe8c001f7d86703`. Also take all 112 requests for 64 [long documents](../long-documents/protocol.md), commitment `7358a2be5c2f65123ffa78ddd14207f4a8d8d57b376f834f7c114f17252225c8`. The rules are fixed before running the page rankers on these sets. Keep all exclusions, errors, impossible addresses and overlaps as defined there. Restrict each query to its book or document, without using the title as a model input. The companion checkpoints could have seen these works. These are two populations with different scoring rules. Never pool their successes.

## One change

Take the first five distinct page addresses from the existing pictured-question 2B encoder, or the entire PDF if shorter. Use the unmodified original 8B visual model on each pair of actual pictures with the established wide sampling limits of 2,560 page and 384 question positions. No transcribed prompt words, PDF text, question rewrites or external calls. Ask in English

> Read the question in the second image. Can it be answered from specific evidence visible on the document page in the first image? Look for the requested facts, including labels, figures and tables. Choose one letter, A or B.

Give these two choices, first in this order, then reversed.

* The page gives the evidence needed to answer.
* The page lacks the evidence needed to answer.

For each ordering take the positive letter's raw logit minus the negative one's at the next position. Average the two differences to cancel a fixed letter offset. Subtract the natural log of one-based retrieval rank and choose the largest result. On ties take the earlier retrieval rank. The rank term amounts to a reciprocal-rank prior if the difference is a log likelihood ratio. We do not assume the logits are calibrated. Record both logit pairs. No fitting or threshold search.

Measure the same rule with the next question image in book order, wrapping inside each book. For the PDF collection, cycle over the fixed request list in source manifest order. Keep the original five pages. In every arm use the original question when writing. Also measure the result with the rank term removed on the original question. Report first-rank, five-page coverage, and results conditional on the nominated page appearing among the five. Use the existing wide Ink writer once per selected physical question and page. Reuse identical prior frozen answers within a question after verifying image identity and settings. The original and exchanged votes contain no answer, reference or page index. Freeze all decisions before any answer join. No retry of unsuccessful generations.

## Decision

Compare correct **page and complete answer** against pictured retrieval at rank one and the exchanged-question control. Report page alone and answer alone. Apply the exact rules from each source protocol, using its indicated page as the only accepted page and retaining its answer normalization. Compute paired 95% percentile intervals on 10,000 PCG64(512137) draws within each title on the books, and resample complete documents with replacement using document-equal means on long documents. Also report raw counts. Require both lower limits strictly positive and majority joint accuracy on both weightings for a reading recommendation in each population separately. For a finding-only recommendation apply the same rule on page accuracy. Report uncorrected contrasts. Verify the decision from logits and answer pixels independently. Disclose actual added latency even for failures.

Limit each GPU phase to one 4090 D and 20 GiB of host memory for four hours. CPU checks have 11 GiB and two hours. Use one CPU thread, no process swap. Keep PDF materials, individual addresses, prompts, scores and answers local. Publish only code, aggregates and hashes.
