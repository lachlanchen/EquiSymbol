# Can a visual reader tell when a book lacks the requested form?

[Question reader](../visual-quotation/protocol.md) · [Public reference edition](../../../docs/forms.html) · [Source validator](../../../equisymbol/visual_dialogue/atlas_book.py)

A dictionary entry can have a seal-script example and no bronze inscription. A choice among the printed values alone will still return a value. Giving the seal form in that case misattributes a drawing. Absence here means that the selected edition has no such picture. Nothing follows about the historical record.

[VizWiz](https://arxiv.org/abs/1802.08218) explicitly considers unanswerable visual questions. [Whitehead and colleagues](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136960146.pdf) study selective prediction. We test a narrower constraint. A six-caption illustrated edition states which kinds of evidence it can hold. The question names one form and one character. Can expanding the set of **competing captions**, while holding the visible evidence and both neural networks fixed, prevent a reader from giving the wrong drawing?

## Rule

Keep the final title and field readers from the visual quotation study. Reproduce the independent reader on the public atlas with the alphabet of its titles. For each recognised page use the same one-row choices, caption scores, ties and returned ink as in the original procedure. Add a veto. Give the same visual network the missing captions in the edition's normal print. Never give it missing drawings. Keep the original response only if its score strictly beats the strongest absent caption. Keep the original response if there is no absent caption. Withhold a tied or losing answer. A failed title, missing page or unreadable layout remains a failure to open. Compare against always returning the chosen row after a successful opening and against always declining. No new trainable weights, new threshold, alias table or question parser. Deduplicate caption work by the actual pixels and disclose caching. Preserve the underlying choice for audit.

## Questions and release

Use every one of the 1,628 titles of the supplied [Commons edition](../../../docs/forms.html), including entries with one drawing. Request each of the six forms in atlas order, in both languages. Keep missing forms. Make these questions using the actual heading H and the following names F. Use the ordinary compositor. Also photograph the first 64 titles sorted by the hexadecimal SHA-256 of UTF-8 `public/459/` followed by the title, with the alternative typeface and damage 1 + (the first eight hex digits modulo 31). Use that same order for examples.

* Please show the F form of H.
* 请给我看“H”的F。
* In sequence, the names are oracle bone / 甲骨文, bronze inscription / 金文, Spring and Autumn / 春秋文字, Warring States / 战国文字, seal script / 篆书 and clerical script / 隶书.

This is a census of structured requests in a public edition. Training and earlier demonstrations may include the same signs, captions and illustrations. It is a check of operation and availability under two fixed phrasings. Hold no claim of unfamiliar headings, open-ended conversation, archaeological dating or separation from the illustrated teaching sources. Sign the request list and source image addresses first. Freeze accepted and rejected answers, returned PNG and glyph channel bytes, visual scores and actual positions before scoring. Include every question in its stratum. Independently verify each offered drawing by its original picture pixels, matching both the heading and the source occurrence, and count answers made after a wrong heading. A correct rejection on an absent question must open the right page and decline there. Count every wrong opening as wrong in both strata. Report silent failures separately from explicit rejections.

## Decision

The primary measurement in each language gives equal weight to exact returns on present questions and correct rejections on absent questions. Resample 1,628 titles with replacement, carrying all six stages together (10,000 draws with PCG64 seed 1200459, same draws for both languages). Report 95% percentile limits on the difference from the original and always-decline baselines. Report matched gains and losses, net harm with one wrong attribution as costly as one correct answer is valuable, coverage and precision. Report damaged questions separately. Recommend the guarded reader for this task only if, in each primary language,

* the lower limits against both baselines are strictly positive,
* at least 75% of all originally correct pictures survive,
* at least 75% of all original false returns on absent questions are removed.

A failure leaves the policy experimental. Always report individual success and failure examples in the fixed order, including incorrect declines and false returns where present. Show the decision and source credit in the local interface. Keep both controls. Use one CPU, 10 GiB, no swap and at most two hours per source, inference, scoring or replay step, serial with other project jobs. Clock the unbatched question through its complete answer and the incremental cost of the guard. Exclude the separately reported load time. No new GPU learning.
