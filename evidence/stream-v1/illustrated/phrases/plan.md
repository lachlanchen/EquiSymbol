# Recognizing an index term under unfamiliar phrasing

Changing the question [cost 32 Chinese answers](../address/) in a
reader that localized almost all calibration titles. English retrieval
also failed on ordinary words. Keep these readings and the original
writer. Test whether training on **variable surrounding language** helps
the same visual architecture. Change neither the feature extraction nor
the answer procedure in the main comparison. Keep the original spelling
model and the 82,882-parameter ink model as controls. Use one literal lookup
only. Never retry or rewrite an incorrect decision.

## Two kinds of evidence

Before any new training, select a separate set of **reader questions**
from original development collections. Use only questions, ids and hashes
from [Baidu DuReader 2.0](https://github.com/baidu/DuReader)
(search and Zhidao) and [Microsoft MS MARCO](https://microsoft.github.io/msmarco/)
(v1 passage ranking development queries). Use these as noncommercial
evaluation material only. Keep their original spelling, punctuation and
case. Do not use answers, click signals or suggested titles from a model.
Restrict to short unambiguous lexical questions where the entire focus
is a single contiguous word. Deterministic full-string patterns in the
selection script provide labels. They are unavailable to the reader and
will never correct a reply. Require a literal normalized shelf hit. For
each source language take at most 128 distinct title families in hash
order, one request per family. Retain smaller sets whole. Report counts,
domain coverage and actual language separately. An English word can be
the subject of a question in Chinese. The sources may have appeared in
previous studies or initial language learning. Do not claim a clean
pretraining split. The answers to general search questions are outside
this test.

Independently use new **controlled prompts** for the full task.
Return to the original [two-form roster](../panel.json), excluding
all previously reserved families and demonstrations. Take up to 128 further
families in original hash order, prioritizing calibration families over
training families. Count these separately and retain the old spellings,
pictures and two reference drawings. Also take 128 different families
with complete English origins from the calibration pool using the earlier
English eligibility rules. Order them by SHA-256 of the normalized head
with prefix `phrase-v1/`. Exclude the previous 128 English test families,
along with any reader-question families. Freeze all prompts and selection
hashes before preparing updates. Use both languages equally often, alternate
stage order and exclude the new families and all exact requests from the
new training. Document earlier use of the pages, including fitting by the
illustration writer. Interpret generalization as transfer to new requests.

## Measurement

Keep the original requests and all misses. Score literal title, actual
page and, on single-character questions, the complete illustrated answer
and grounded citation as in the [earlier comparison](../address/plan.md).
Repeat on the original historical drawings. Use a further two-character
test where paired questions differ only in the requested position.
Count success on both directions. Report the diagnostic reversal on
the earlier failed tests separately. Keep user questions and answers
private. Inspect at least the first four complete examples per condition
and both previous browser cases. Compare all methods on the full roster.
Use paired family bootstrap intervals with 10,000 percentile draws from
PCG64(20270105). Use each cluster once per sample position.

For illustrated questions require a positive 95% lower bound on the
change in complete direct answers against the previously tested ink
reader, and lower bounds above −0.05 against spelling on direct and
drawing complete answers, direct grounding, and English lexical titles.
Require a direct majority in each language. For real search title
accuracy require no more than a five point loss against spelling on
each source language with at least 32 questions. Otherwise report that
language descriptively. If the rule fails, keep the existing default.
Quote-only requests and general dialogue have their own tests. These
panels establish neither semantic equivalence nor deployment safety.

Only one GPU job at a time. Set a training recipe with initialization,
source and implementation hashes and optimizer schedule in advance. Allow
at most three hours and 17 GiB device per fit and six hours with 19 GiB
for full generation, two host cores and 14 GiB. Allow one CPU core,
6 GiB and two hours per preparation or audit. Disable swap. Preserve the
images and all individual responses locally.
