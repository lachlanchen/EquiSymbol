# Where does a visual translation lose its way?

Only [two of 256 translations](../README.md) ended naturally. A request can miss its end for several reasons. A productive sentence can be longer than the available actions, the reader can interpret the same letter in different images or the generator can get stuck on a repeated mark. This diagnostic concerns the [completed large writer](../fit.json) alone. It uses previously scored prompts and their actual images, with no tuning, model calls or changes to stored grades.

## Two views of repetition

Use every translation in the original [sealed release](../generation/freeze.json), keeping OPUS and FLORES, target English and Chinese, and the two comparators (native assistant and translation reference) separate. On raw text including spaces, find the first position at which a run of at least 16 positions with at least four repetitions and a period from one through 16 has been observed. Require two different signs for the supplementary varied-run count. Test the exact same definition on the original answer cells, with complete RGBA and geometry as the identity. Report the fraction of all replies with a run, the mean fraction of the page remaining after the first detection and the fraction with a periodic suffix. Do not interpret repeated words as conclusive evidence of a loop.

Compare the concentration at the end of a response with that at the beginning. Count distinct four-cell sequences among all full four-cell windows in each of the first and last 48 cells, restricting these comparisons to responses with at least 96 cells. Give both name and image results. Give counts of all low-confidence drawings and non-drawing actions, the longest answer, lengths against the original target and exact natural stops.

## Content and extent

Using the earlier sentence chrF2, score the complete answer and its prefixes through 24, 48 and 96 cells. Include the prefix ending just before first run detection and an oracle prefix of the target's own character count. The latter two diagnostics must not change actual answers. Also measure sentence chrF2 against the next reference within language and source, as in the original grade. For each prefix, report its normal reference versus exchange contrast, unrestricted content gain over the original entire answer and 95% intervals over the same sentence units as the prior study (10,000 PCG64 draws, seed 8123240). Confirm the original scores to roundoff before drawing any conclusions.

If over half of all replies show repeated physical images, prioritize correcting the drawing history. If only names repeat that often, prefer a readout or representation change. If neither does and the oracle prefix offers little gain, do not propose a stopping fix alone. The study is exploratory. No prefix is a new translation or a substitute for a natural end. Only aggregate counts and hashes may leave the host. Use a single core, no GPU, 5 GiB memory, zero swap and at most 20 minutes.
