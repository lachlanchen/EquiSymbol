# When the requested answer is one picture

## Why change the decision rule?

In the [original transfer test](../../../transfer/), a writer sometimes selected a wrong piece of a page. Even after selecting one picture it could add more ink. The [interval comparison](../protocol.md) changes the learned selector. Its [upper bound](../ceiling/protocol.md) keeps the free first action fixed. Here the user can supply exactly one additional fact about the answer. They want **one picture**. The sign itself, its position and even whether to copy or draw are unknown. No labels are needed. This optional constrained call cannot replace or rescore free generation.

Register before fitting Plain and Switch or examining their outputs. The original writer and later Shared retention results are known. These are reused questions with an assigned picture role. They do not test historical interpretation or fresh generalization.

## Which outcomes are the same?

At an empty answer, let a legal first action be a particular drawing, an interval copied from the page or a structural event. The current action distribution factors into verb, start and end, or verb and picture. Renormalize over the actual support. A returned image is its width, height and actual RGBA bytes. Do not use a reading, a digest alone, normalized similarity or the source position to identify it. All labelled metadata is excluded. For each image x measure

- P(x), the mass of every initial action starting with x, including longer intervals.
- A(x), the mass of initial actions printing x alone.
- S(x), the mass of initial actions printing x alone followed immediately by an actual stop, summed over all such paths.

The last factor must use each route's own visible feedback. Copies of the same original have the same feedback. An original whose bytes coincide with a drawing can have a different feedback measurement and must retain its own stop probability. Controls such as a field break are visible events even though they have no image. A lookup followed by writing is outside this one-event request.

Choose the largest S(x), **without** supplying a target gallery. All legal individual source cells in any field and the complete drawing bank compete. Use the first legal source position then the original drawing-bank order to break ties, keeping one position for each exact duplicate. Expose a representative route and the summed score separately. This constrained comparison is also meaningful if the unrestricted model would almost always prefer a longer answer. Report the absolute probability of the answer. Do not call it a probability of correctness.

## Check the result without enumerating every future

For unscored x use S(x) ≤ A(x) ≤ P(x). Check stops for the leading A candidates in descending order in blocks of up to eight distinct pictures. A strict lead over the maximum remaining A proves the optimum among singleton replies. Cap at 64 distinct candidates per request. Treat unresolved ties or any other unresolved result as an abstention and count it wrong, without dropping the query. At the last available step also check whether the chosen score is strictly above the largest competing scored singleton, every unchecked P, every scored P(x)−S(x) including that of the winner, and each initial control probability including empty termination. This sufficient condition certifies the same unique mode even against longer complete visible answers. Failure of the sufficient condition makes no claim about their ranking. Confirm both bounds on finite exhaustive and duplicate-route fixtures.

Use log scores in binary64 after network evaluation, with a conservative positive log margin of 0.000001 for the strict certificates. Bind the neural implementation, arithmetic order, float precision, batch size and actual evaluated scores. State clearly that this is a check for the evaluated distributions, not a rounding proof about a real-arithmetic network or a new forward pass.

## Cases, controls and release rule

After the [earlier transfer](../) and its ceiling have both closed, evaluate the trained **Shared** model and the same frozen writer with the **Switch** interval update. Use their exact weights and the original 1,440 prompts with a mark in the passage. For 180 articles there are two assignments, two questions, and intact and erased versions. Retain all 64 English and 64 Chinese two-paragraph pages and all 52 English single-paragraph pages. Prepare every query without fetching reference roles or candidate markings. Seal both full predictions before joining answers. No gradients or model selection.

Compare four decisions from the same distribution. Take the most probable individual one-cell first action before pooling, the most probable pooled singleton A before the stop, the most likely first picture P and the completed singleton S. These are four **constrained** decisions. They receive the same advance knowledge of the requested answer size. Record prior true free successes separately with their actual stops. Check identity against the held drawing, with one point only for exact dimensions and bytes. Recover every pooled probability and sufficient certificate independently from the retained log probabilities. Check whether the same glyph was available through several first actions and report actual label-free and blank-question outcomes, the number of inspected pictures, and unresolved cases.

The primary question is whether S improves on A for Shared on intact questions, using the number of pages with all four assignments correct. Each original article supplies one observation. Draw 10,000 paired bootstrap samples of pages within the three strata with PCG64(8126007), in order English two-paragraph, Chinese two-paragraph, English one-paragraph. Pool in proportion to the observed page counts. Require a positive lower endpoint of the central 95% interval for S−A and S−erased S, no stratum with a decrease in the proportion all four correct relative to A, and at least 95% singleton decisions resolved overall. Otherwise keep the comparison as an optional constrained interface with no claim of improved reading. Report Switch, individual hits, first-action and unrestricted comparisons as secondary. No default change.

## Costs

Use one host core with no swap, at most 16 GiB host memory and one 4090 D with at most 19 GiB allocated, at most 60 minutes per neural arm. A CPU-only scoring or independent recount has 8 GiB and at most 45 minutes per stage. Retain the raw questions, outputs, per-picture maps and weights privately. Release code, aggregate results, cost and digests. No restricted page or answer may be added to the public examples.
