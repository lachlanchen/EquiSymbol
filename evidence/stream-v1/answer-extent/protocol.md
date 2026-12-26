# How much of the answer should a reader return?

A reader can recognize the right characters and still omit a crucial part of the answer. In the [proportional pilot](../printed-language/) 15 of Plane's 32 replies were nonempty proper substrings of the annotated answer. On [96 reserved pages](../spacing-transfer/) after changing white space, this happened 101 times on square type and 96 on proportional type, out of 192 each. Of those 197 fragments only 44 began at the start of the answer. Simply continuing to write after the first stop cannot fix the other 153. These descriptive counts ignore white space and precede the new comparison.

**Question.** Can a single reader see what it has just written, go back to the pictured source and return the complete phrase? An answer that is too short on either side needs a new beginning as well as a new end. Test the instruction itself and the effect of training separately. The familiar scores and error pattern motivated this study. It is development work.

## Reading, then reading back

Use [Plane](../reading-rotation/) with the reversible [Flow](../page-phase/) change in white space throughout. Keep the complete page and the displayed glyphs, including unusual shapes. The first reading uses the unchanged instruction, including “the shortest matching span”. The second reading replaces **only** “the shortest” by “the complete”. Use that same new instruction with and without a second picture. The second picture, if present, is composed entirely of the first reply's **displayed marks** in order. No proposed spelling, model scores, answer coordinate, annotation, external recogniser, candidate list or target width may enter that picture. Blank replies yield a white image. No token history from the first reading survives into the second. Both passes must produce their answers through actual visible feedback, under the original limits. Keep all failures.

Give a single new rank-eight update the complete-answer task, with and without its own first reading, once per view of each training question. Use the 649 [fitting articles](../twin-print/) and no other labels. This gives 2,596 first readings (two questions and two layouts) and 5,192 lessons. Keep the base and Plane fixed. Teacher forcing on the annotated answer is allowed **only** for that final writing loss on the fitting pages. Do not teach the reader which first replies were correct. Fix optimizer, ordering, input and memory policy before the new reading or fitting.

## What would count as an improvement?

Keep the reserved 96 articles with all four printings per article and the earlier 32-question pilot with both printings and all erasures. Verify the existing 384 Plane decisions in the first set by regenerating the first reading on the same printer images. Also carry the original zero-update reader's earlier Flow answers on those articles as a comparison. For each new source evaluate these complete-instruction conditions, starting from a fresh history each time.

* Plane alone. This one-word change tests the instruction.
* Plane with the first reply. This tests a second look without new training.
* The new update alone. Compare it with Plane alone to measure adaptation without a visible first reply.
* The new update with the first reply, the proposed reader.
* The new update with the reply to the other question on the same page, same print and erasure if applicable. Count identical images too. The recipient question and its source never change.

Every condition is evaluated even when the previous answer was wrong, cut short or blank. Judge exact, naturally stopped answers within both original 128 limits after deleting white space only. The primary unit is one **complete article**, two questions right on both prints. Require the lower endpoints of paired percentile 95% intervals to exceed zero against all of the first reading, the new update alone, and the other question's reply. Also require a positive lower endpoint against the stronger earlier baseline of Original with Flow. Draw 10,000 bootstrap samples of 96 articles with replacement using PCG64 seed 1200485. Carry all questions, layouts and conditions together. Report wins and losses, differences for each print, the instruction effect, original fragments, extensions at either end, truncations of correct answers and other changes. Check the case of fragments within longer reference answers independently of their ordinal on the page. Do not award credit for a semantic paraphrase or a strict substring.

Apply the [earlier pilot criteria](../printed-language/protocol.md) to the proposed reader. On the continuation task the exact original Plane path is unchanged. Authenticate and carry its original blinded pilot readings and stops. There is no new generation or grading of book passages. All four article comparisons **and** the original pilot criteria must hold to recommend the change for further confirmation. No deployment by trial selection. Publish the full result even if the simpler formulation works better. Do not treat these same pages as a new confirmation. Do not open or rescore DRCD.

## Resources

One 24 GiB 4090 D, ≤94% allocator fraction, 20 GiB host, no swap and a single CPU core. At most three hours each for the first readings, the fit and the complete-answer generation, two per preparation, preflight and verification stage. Report additional parameters and storage, model and vision costs, prereads, train and inference time, measured board intervals when available, failures, and both call counts. Recount every reported success and interval independently after the joint output seal. Publish aggregate measurements with signed local source and response ledgers. Keep all private source wording, answers, trial weights and images local.
