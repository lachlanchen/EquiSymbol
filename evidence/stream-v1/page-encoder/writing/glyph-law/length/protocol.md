# Does the picture writer need a longer line?

The [original free translations](../translations/result.json) fix a failure and an experimental choice. Shared failed the 90% stopping test in both English groups. It hit its allowance of 192 decisions on 63 OPUS and 69 FLORES answers. Eighteen and 23 of those, respectively, ended in an exact repeated visual pattern. All nine capped Chinese responses had such a pattern. The same allowance can span different amounts of language in different scripts. The reference comparison at 192 remains primary. This is a follow-up on the same requests.

## One change

Double the action allowance to **384**. Generate all 2,048 requests again with Address, Repeat, Dense and Shared. Keep the original greedy algorithm, batch composition, precision, model, camera and visible boundary. No trimming, forced stop, prediction rescoring, change to an earlier mark or choice of reply using references. Verify every preserved decision and its exact emitted cells through the earlier endpoint. For an earlier natural ending require the complete original reply. Report any differences and withhold a length-only interpretation if prefixes disagree. Bind the four complete sets before scoring. Keep both archives. The earlier text assistant is a separate comparison with a different unit of generation and no change of allowance.

## What would count as useful?

Use the [original scoring rules](../evaluation.md), learned interpreter and literal inverse. Count failures at 384 as zero even when a prefix looks promising. Resample whole pairs in the same order as before, PCG64(8126005), 10,000 draws. Report the 95% two-sided percentile intervals, all four language-by-corpus groups and their unweighted mean.

1. Require at least 90% valid endings for Shared in each group, a strictly positive lower endpoint on its mean stopped chrF2 change from 192 to 384 and no group mean loss greater than 0.02.
2. Separately apply the original visual quality requirements against all **extended** controls. Drop the text parity claim from this follow-up. The length comparison cannot revise the original qualification.
3. Report how many formerly capped answers finish, their chrF2 under actual and cyclically mismatched references, and how many now finish on a physical loop. Split these results by the [original loop flag](../../../../../../research/glyph_law/translations.py) measured before the extension and by target language. Do not interpret lack of an exact repeated pattern as evidence of coherence.
4. A cheaper optional policy stops after 192 when the existing physical loop flag fires, retaining the failure rather than inserting a successful stop. Report quality, action counts and new caps with that policy analytically on the paired paths. Do not infer wall time from saved actions.

Publish the setting as an option if the first requirement passes, with both time and quality. Retain the original limits for all earlier and registered replication tests. Preserve the existing default regardless. Any claim about generalization will need a new cohort. Keep sources, traces and translations private.

Run serially, one RTX 4090 D, 19 GiB allocated GPU memory, 16 GiB RAM, one core, zero swap and 90 minutes per arm. CPU signing, scoring and verification each have 8 GiB RAM, one core, zero swap and 90 minutes. Report actual generation time and board energy. Stop on failed integrity, resource or replay checks.
