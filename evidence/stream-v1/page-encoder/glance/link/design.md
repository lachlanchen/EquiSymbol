# A question in one hand, a passage in another

A reader that looks for repeated image runs can exploit the printer. Earlier experiments sometimes called a page mixed because different letters used different faces. The same article and character nevertheless chose the same face in both question and passage. A typed question beside a photographed book need not have this property. Can a very small model restore the missing correspondence using the two visible streams alone?

[ChineseBERT](https://aclanthology.org/2021.acl-long.161/) studies several fonts alongside other linguistic inputs. [Yuan et al.](https://arxiv.org/abs/2609.01147) discuss visual shortcuts and layout in pixel pretraining. In this experiment the only learned change is the comparison used for repeated marks. The actual visual features, span network and returned ink are fixed. Comparing pictures and naming a character are separate operations.

## Intervene on the printing

Take exactly the reserved fourth articles in [the new source roster](../fresh.json) in their committed order. The answer file stays closed until all new answer locations and pixels have been frozen. Keep every question in its original Pango print. For each question prepare these views.

* **Same** retains both original streams.
* **Across** reprints only the passage clusters, using Lato Regular and AR PL UMing TW with Noto Sans CJK Light TC as fallback. Fit each nonempty cluster on white in one 32-pixel square. Retain the original picture when a cluster contains several scalars, is whitespace, has no supported outline or would disappear. Preserve the cluster boundaries, including shaped ligatures. Count all replacements, unchanged pictures, fallback and aliasing.
* **Forms** for the Chinese articles uses the same printer after a partial, reversible change of character form. A single scalar changes only for a nonidentity one-to-one pair in the locally sealed simplified-to-traditional and reverse character lists distributed with [OpenCC](https://github.com/BYVoid/OpenCC). If the new picture cannot be printed, use the unchanged character in the alternate print. This is a controlled stress test of selected variants. The resulting page can still contain simplified characters. No regional vocabulary conversion or inference of historical meaning is intended.

Do not filter on usable letter count, score or availability of a matching span. The gold criterion is return of the original locations with **all the pixels of the displayed version**, allowing every previously accepted occurrence. Preserve every printed source and answer privately. Bind clusters and image hashes before any training on character forms. Report results separately by language and printing and show the incidence of answers containing substituted Chinese forms.

## Match an image locally, reason over the whole document

The body is the terminal [shifted reader](../design.md). Keep it fixed even if its independent reading test fails. Give a second comparison with the original pretrained 40,566,178-parameter visual reader as a separate reference. Neither network gets the words of the passage or the letters' names.

Train the small matcher on the original 34,840 training character addresses and their existing type calibration pictures, optical variants and typed pictures. A training label denotes either one character or the two members of one reciprocal pair above. The new print, every reading question, answer and page, and the new question scores are excluded. The character lists and training class IDs are absent during inference. This allows supervised exposure to the character classes, including familiar simplified and traditional variants. It does not qualify as zero-shot variant recognition.

Use a shared 256-to-64-to-64 network on the normalized thumbnail, with a nonlinear hidden layer and unit Euclidean output. With biases it has 20,608 parameters. Draw 256 different classes per batch, with two independent views of each. Use reciprocal cross-entropy on the cosine similarity matrix, fixed temperature 0.07, 8,192 updates with a cosine schedule and one seed. Balance ASCII letters and other classes. Include difficult negatives by sampling an entire set of ASCII letters in each batch. Do not use any downstream dev or test scores as a training criterion. Freeze the terminal weights. Record exposure to each paired variant and type, parameter counts and actual costs. The combined narrow model must remain within 405,661 inference parameters.

At inference keep every exact match between question and passage. Among the remaining distinct physical marks accept only reciprocal nearest neighbours with cosine at least 0.65, and with both margins to the next distinct candidate at least 0.05. Exclude empty marks. Keep the comparison conservative by checking the margins against all distinct nonempty marks, including marks already matched. A tie gives no new match. Transfer just the resulting equality relation to the ten features that ask whether either end of a run of 1, 2, 4, 8 or 16 cells is present across the two fields. Do not canonicalize or replace the input shown to the rest of the model. Never replace a chosen original cell.

Run five paired conditions in the narrow reader on every input.

1. Exact pictures, the original comparison.
2. The learned relation, the primary intervention.
3. The same rule with cosine directly on flattened ink, without learning.
4. A cyclic shift by one of the newly matched passage types, preserving the exact matches and number of links. Break the order by first occurrence in the question. One added link stays fixed.
5. The pre-intervention equality relation from the original two Pango streams, applied to the new pictures by position. This counterfactual control requires information unavailable in an anonymous image.

In the full reader compare exact pictures with the identical learned match relation. Use answers without new adjustment or postselection. Test whether the intervention also applies at a different scale. Compare restored and lost equality edges and ten-channel run flags with the same-print reference. Also check correspondence against original cluster strings, which may differ from the pictured reference on visibly identical marks. Distinguish mark identity, finding an answer and exact visual reproduction.

## Decision

Resample whole articles as pairs, 10,000 PCG64 draws with seed 602165, and report percentile 95% intervals. For an improvement on independently printed passages require a strictly positive lower limit for learned minus exact and learned minus shuffled, in both languages. Require the same-print lower limit against exact above −3 percentage points in both languages. A claim about the additional form intervention also needs its own strictly positive lower limits against exact and shuffled on all Chinese articles in that view. Report all conditions regardless of outcome. Compare against raw cosine explicitly. A gain over the exact reader alone cannot show an advantage over a simpler approximate comparison.

A failure leaves the reader unchanged. A pass permits offering the matcher as an option with the extra work visible. Do not count picture selection as general generation, language interpretation or a speed improvement. Time the extra matching cost on the CPU and report unbatched end-to-end cost, parameters and storage. One GPU fit, capped at 20 minutes, two CPU cores, 10 GiB RAM, 12 GiB on one GPU. One evaluation at a time with the same limits except 16 GiB RAM, 19 GiB GPU and 90 minutes. CPU-only jobs get one core, 5 GiB and 90 minutes. No swap or simultaneous heavy jobs.
