# When should a reader discount its own writing?

[Original experiment](../glyph-reentry/) · [Recogniser and cost controls](../visual-competition/) · [New bilingual photographs](../bilingual-evidence/) · [Parallel compact reader](../conditional-ink/)

Returning the answer to the page can produce a false confirmation. On 1,584 previously scored English development questions the map found 1,106 regions with correct spelling and 173 with wrong spelling. Showing the actual written glyphs to the visual matcher changed these counts to 1,190 and 126. Among the 288 wrong spellings, it therefore lost 47 locations on balance. We treat this entire panel as training. The new evaluation uses all 4,525 requests in the released EST-VQA test file. At registration the original pictures and questions have been counted, their answer and polygon fields are closed and neither evaluation reader has generated predictions.

## A channel which can fail

One complete question picture and a scene go to the fixed [Ink writer](../ink-prediction/). It emits visible glyphs. The saved map $M_i$ for each proposed region includes its detection confidence. The similarity $c_i$ compares the photographed region to the issued image of the answer. Use the original three scales, weights and first-maximum order.

Give the site two possible explanations. Its outgoing marks may be a clue, or they may be unrelated to the right region. Relative to a perfect match define

$$
 B_i=\exp(M_i-\max M),\qquad A_i=\exp(M_i-\max M+16(c_i-1)).
$$

The new reader returns a piece of the **original image** at the site maximising $(1-t)A_i+t B_i$. It uses neither an optical transcript nor the reference spelling. At $t=0$ this is the earlier combined reader, and at $t=1$ the question map. With nonzero mass on an unrelated response, a weak match cannot drive a location's weight arbitrarily far below its map weight. This is an energy model. Its two terms do not assert probabilistic calibration or independence. We will derive the implied reweighting of the two normalised fields, a sharp per-site robustness test and its consequences for the meaning of the answer.

## One fitted number

Fix the scalar by maximising the number of locations with intersection over union at least one half on the **previous** 1,584 questions. Keep every request even where no proposal covers the target. Choose the smallest representable minimiser of errors. The representable set is $t=k/2^{60}$ for $k$ from zero through $2^{60}$. Convert each observed binary64 weight to exact common-denominator integers. Retain the first site in a tie, including an isolated tie. Enumerate the intervals of the upper envelope of lines on this lattice. Exhaustive rescanning of the original bank at the selected value must agree. This fitting principle has precedents in [minimum error rate training](https://aclanthology.org/P03-1021/) and [lattice search](https://aclanthology.org/D08-1076/). No other adjustment, per-language calibration or future training is allowed. Give the recorded fitting accuracy only as a diagnostic.

## Can returning the original help correct an answer?

The first reader keeps the writer's text fixed. For a separate intervention the same two explanations can emit different spellings at the same site. In the first retain the writer's glyphs. In the second the site itself supplies an identity-free glyph with a secondary reading from the existing PARSeq comparison. Use the recogniser's entire greedy spelling only on a completed nonempty reading when the original answer has a legal full PARSeq variant as previously defined. Otherwise keep the writer's original spelling and stop. Allow no external linguistic edits or document retrieval.

For a proposed site and wording award one unit for a correct location, one further unit for both location and spelling. Under the two competing explanations the best action at each site receives its total site mass plus the largest mass on one wording there. Coalesce the two readings only when the complete normalised, nonempty spellings agree, or when there is a single legal action. Normalise by NFKC, case folding and whitespace folding. Resolve equal wording weights in favour of the original. Resolve equal action utilities by the earlier site. Use the very same fitted $t$, chosen without seeing a recognition outcome. This is a decision under a model of disagreement, not a claim the two readings span all possible answers. Preserve the original photograph crop even when the system changes its spelling.

## Confirmation

Use the fixed source release and all bilingual test questions in their original order. Retain primary JPEG image coordinates. Compare the following outputs on the same photographs.

* Original map and original combined rule, both with unchanged answers.
* The same fitted visual rule with actual or exchanged answer glyphs. Exchange only the visual match term using the preassigned donor in the bilingual study. Preserve the caption being graded.
* A constant, page-independent mixture of the **normalised** combined and map distributions, with one common mixture weight fitted independently on exactly the same development locations and lattice. This control checks the benefit of letting observed agreement affect the strength of feedback.
* The decision with a secondary reading, and two controls which always take the same local reading when allowed at the combined or map winner. Report a further control which gives this secondary spelling the two-explanation reader's location without choosing the spelling by utility.

Lock both parameters and the verified training diagnostic before any transfer predictions or grades. Confirm identities against every development photo by decoded RGB hash, and report overlap separately if present. No transfer labels before the new private emission seal and both original prediction seals. This supplementary trial uses existing original observations and recogniser readings. No new call to the foundation model or recogniser. Bind every selected original region and displayed reply. Preserve the score on every record. Retain private replies and per-case grades locally. Report the whole-system cost, the incremental decision cost and the number of changed spellings. The optical reader has been trained on scene text, with possible prior exposure as described in the original comparison. The primary method does not use its output.

Measure evidence hits by the original EST-VQA rule, the release's continuous answer and combined measures, strict completed exact text, and strict text with an evidence hit. Count all transfers of credit, errors introduced, and locations among the original strict misses. Use exactly the paired photograph resampling scheme of the bilingual study with 10,000 draws and PCG64 seeds 1200462 overall, 1200463 English, 1200464 Chinese. Require positive lower 95% limits for evidence hits versus the original combined reader in **both** languages and lower limits above minus one point for strict joint credit to adopt the visual rule. For attribution to changing feedback strength require positive lower limits on hits against the constant mixture in both languages. For revising spelling require positive lower limits for both strict text and strict joint credit versus the combined reader in both languages. Otherwise retain the original readers and report narrower effects separately. State exactly which spelling changes the secondary alphabet permitted. No extrapolation to full dialogue.

Use one CPU core, at most 8 GiB RAM, zero swap and two hours per phase. Keep one heavy project owner at a time. Record the actual base costs separately. Preserve failures. Corrections of mechanical errors must retain the original measurements and require a separate entry.
