# Visual insertion on Chinese requests

The [32 wordings](selection.json) and their 1,024 tests are locked. Each of the 256 families gets two prompts from different positions in the list and both orders of the same two original illustrations. The terms below fix the experiment [proposed here](plan.md).

## Sources

Use training turns only from the existing Chinese [conversation](../../../chat/conversation.json) and [instruction](../../../chat/curated.json) banks. Read up to the first 524,288 usable distinct user turns per collection. A turn must have at least eight visible cells after whitespace collapse and at least half Han characters. Use Belle, Alpaca Chinese, COIG translated and exam questions, CQIA and CrossWOZ. Preserve only the original local text. Choose a bank in proportion to the square root of its number of retained questions, then choose a turn uniformly. Skip empty banks. Crop turns longer than 80 positions at random. No extrapolation to spontaneous speech or actual use of a dictionary.

Create 1,048,576 pairs, seed 841602. Draw a single Han character for seven of eight cases, a one-to-twelve letter alphabetic entry for the rest. Use only the original training titles after the [previous exclusions](../books.json). Choose the position uniformly among all gaps. In half of cases remove up to three successive characters, before inserting the subject. With probability 1/4 put paired quotation marks around the subject in both versions. Keep those marks in place. Randomize all remaining context cells for the control using Fisher–Yates. Reject either side if the subject appears twice, the question matches an exclusion, or a training subject belongs to a held family. Keep collisions with a single character inside normal text as exposure information. Reuse the existing visual bank for existing inputs. Encode any new context cells with the identical ink and fingerprint functions. No reading ID enters the neural network.

## Training

Load the previous [paired weights](../fit.json). For each arm train two passes over the same new bank interleaved one-for-one by update with ordinary rehearsal on the old supervised bank. Use independent ordering each pass and exactly the same schedule for both arms. Bucket by input length in multiples of 16. Use 192 new requests at a time, retaining the final partial batch. Take the next old packed batch from its original deterministic shuffled schedule. Preserve block relations and their previous loss on the old batches. New examples use marginal span loss on the true boundaries only.

Use seed 841603, BF16 matrix arithmetic with FP32 weights and losses, AdamW with 0.00025 peak, 4% warmup and cosine decay to 5%, betas 0.9 and 0.96, weight decay 0.02, norm clip 2. Verify both epoch snapshots and report the original validation loss at each, selecting only the terminal state. The visual stem, writer, word and picture heads remain unchanged. Stop on nonfinite results. Publish token, time, host and GPU accounting separately from quality.

These two conditions test how a learned model uses the order of the non-subject words. The scrambled condition may still identify a rare subject. It is a frequency and exposure control, with no expected chance value on natural language.
