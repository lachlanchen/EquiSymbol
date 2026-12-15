# Two questions about a person on a printed page

The matched [language teacher comparison](../../../../jepa/semantics/) left many pairs with two misses. A reader can recognize individual fragments while assigning them to the wrong subject. This study tests one change, a soft preference for a common row in a joint answer distribution. The reader still has to interpret the pictured question and decide when the subject is absent. The two outputs are original sequences of page crops. No requirement to transcribe the name or year is imposed.

## Material and selection

Use the [accepted source roster](../sources.md), including every eligible training, development and test entry on its original page. No changes in the 673, 150 and 169 leaves or 1,385, 292 and 315 people. No official DRCD test data or teacher model. Train only if the camera meets the [prior conditions](../optical.md) and the independent geometry check passes. Retain the winning view without further selection. Do not infer from printed headings in metadata. FIT uses the saved segmentation with both chosen locations as labels when individually admissible. A missed field is unknown, a query about an absent subject has two explicit refusal labels. Keep all miss counts and all held camera errors. A page without a usable grid supplies no training gradient and no held credit, including refusal credit.

Render each question in the original training press. Use exactly the following eight training forms, paired by row. X stands for the full name, with given name before surname. The two model answers must reverse order within a row.

| Date first, heading second | Heading first, date second |
|---|---|
| Find the year for X. | Find the name for X. |
| What is the birth year of X? | What is the listed name of X? |
| X, year of birth? | X, name in the book? |
| Which year is given for X? | Which name is given for X? |
| 请找出X的出生年份。 | 请找出X的书中姓名。 |
| X是哪一年出生的？ | X的名字怎样写？ |
| X的出生年份 | X的条目名称 |
| 书中X的年份是什么？ | 书中X的姓名是什么？ |

Evaluate the first and eighth rows as familiar forms and two new pairs as changed forms. In English use “When was X born?” and “How is X listed?”. In Chinese use “X生于哪一年？” and “哪一条是X的名字？”. Include both the real name and the prespecified absent name on every row. Report both roles and both languages separately. Repeat with just the real name replaced by blank cells, retaining all other marks and the exact width in cells. Also erase all question ink at the same length. The paired questions in the two familiar rows are length matched. A length-only reader cannot choose two ordered pairs that reverse correctly. The two changed rows test limited rewording. They do not constitute a general conversation benchmark.

## Training

Train two [identical networks](method.md) from the same random initialization, seed 606281. Each uses all available complete pages, a batch of the two role orders about a person and both absent controls for that person, and one optimizer step per person per epoch. For each of three blocks use all eight training question pairs once per person, ordering persons and templates by fixed seeded permutations. Train for 24 epochs. Use AdamW with shared [schedule](../../../../../../radial/ilm/point_learning.py), peak 0.0012, four percent warmup, norm clip one. Preserve initialization, streams and every terminal model. The two fits differ only in whether the [binding factor](../../../binding/) is used in the likelihood. For each model measure both independent and grouped decoding with identical input and identical scores. The factor for a common starting row, or two refusals, is the number of nonempty automatic lines plus one. There is no requirement that answers start on that row.

## Decisions

Primary comparison is grouped training and decoding minus independent training and decoding. On each positive request require both intervals in the requested order. Each must contain the horizontal midline of the corresponding printed region, overlap in horizontal and area IoU by at least 0.5 and satisfy the same validity predicate as training. Report all four train and decode combinations, individual fields and at least one right. Also require that the very same requested person be found in both role orders, on both familiar rows. Average those two binary reversal indicators per person as the main outcome. Separately count simultaneous success on the two different people chosen by the cyclic donor, on distinct-year pairs, and the frequency of returning a different entry's pair.

Calculate reported contrasts as person-weighted proportions. Sample entire connected page components with replacement within a split for 10,000 paired percentile draws, NumPy PCG64 seed 606282 for development and 606283 for test. Aggregate successes and denominators before division. Preserve all repeated names, queries, cameras and decodes in their original component. Also report the unweighted mean across components. Omit zero-denominator draws for subgroups and count the omissions. Intervals condition on this one fitted pair and this edition.

Claim a grouping gain only if both main lower 95% limits exceed zero and familiar double-refusal accuracy does not regress by more than three points (lower bounds above −0.03). For an experimental two-field deployment additionally require, on both splits, more than half of familiar positive queries with both locations, at least 80% double refusals for absent subjects, and positive lower bounds for intact minus name-erased positive joint accuracy. Evaluate those operational safeguards separately on the independent reference. Keep the reference if the grouping gain fails. Publish the optional grouped reader if the gain holds and the operational checks pass. No change to the general default. A failed deployment decision calls for a diagnosis of optical misses, localization, refusal and reversals. Never select a checkpoint on these pages.

Report a stricter check for useful dates. All four digit centres must lie in the returned physical cells, no other printed character centre of that line may be included, both localizations must pass and the heading must cover every non-space character centre. Preserve raw output hashes, address, stop status, unnormalized scores and private per-answer cell evidence. Verify literal source and output pixels independently and recount winners from the full scores. All splits and all models must be frozen before opening development or test labels. No private wording, pages or samples from the book are released.

## Cost limits

Preparation, independent checks and grading each use one CPU, at most 5 GiB, no swap, at most 90 minutes per phase. A single training job may use one RTX 4090 D for each independent fit at once. Each accelerator phase has at most 18 GiB of allocated device memory per GPU, at most two CPU threads per GPU and at most 20 GiB total host memory without swap, for three hours. Write public hashes and aggregate resources, retain page arrays and answer ledgers privately. Freeze the training configuration before the first update.
