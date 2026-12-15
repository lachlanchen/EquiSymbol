# Which line answers the question?

A scorer with 70 coefficients chose a relevant line on **389 of 853** answerable [WikiQA](https://aclanthology.org/D15-1237/) questions. Scoring one glyph at a time gave 277. Reading only the length and location of each line gave 393. Shared runs of glyphs help identify a match, but a simple preference for some parts of a page was equally competitive on this set. The [joint criterion](protocol.md) failed. The scorer is an optional way to inspect and quote candidates. The default reader is unchanged.

## Transfer without fitting WikiQA

We fitted three log-linear models on 69,708 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) training questions and 369,005 candidate sentences. A question had to identify a single sentence containing its original answer. Both question and candidates were rendered before scoring. Each fit maximizes the conditional probability of the labelled sentence among all sentences on its page with a common quadratic penalty. No answer words, character IDs or external encoder enter the features. [Preparation](preparation.json) and [fit](fit.json) give the counts, exclusions and optimization trace.

A [suffix automaton](../../../../../radial/ilm/overlap.py) built on the reversed question measures the longest shared run at each start in each direction. The alphabet consists of exact width, height and RGBA tuples. Each of eight widths from one through sixteen marks supplies eight coverage, rarity and position measurements per candidate. [Ordered](../../../../../radial/ilm/neighbourhood.py) uses all 64 along with six layout features. Single uses the eight measurements at width one and the same layout terms. Layout uses only the six. Both the question and the page must use compatible glyphs. Substituting a different typeface on one side can remove matches.

The primary evaluation uses the [publisher's training partition](https://www.microsoft.com/en-us/download/details.aspx?id=52419) solely as an external collection. No WikiQA data entered fitting or parameter selection. We excluded 42 of 2,118 questions sharing material with the [repeated development comparison](../). Among 2,076 retained questions on 1,957 documents, 1,223 lacked a labelled relevant answer. The remaining 853 came from 833 documents. Font failures counted as misses on all 23 affected answerable questions. The study did not access the test or combined files.

| Model or intervention | Relevant first / 853 | Mean reciprocal rank | Relevant first / 671 long | Development / 126 |
|---|---:|---:|---:|---:|
| Ordered |389|0.612|310|61|
| Single |277|0.511|219|48|
| Layout |393|0.621|349|66|
| First sentence |369|0.606|293|64|
| Ordered, question replaced by blank keys |166|0.392|119|17|
| Ordered, question reversed |184|0.420|134|25|
| Ordered, candidates in reverse order |372|0.594|299|64|
| Single, candidates in reverse order |179|0.407|137|35|

Long means every labelled answer exceeded 96 glyphs. The development column covers 126 answerable questions among 296, with two answerable rendering failures. All methods received candidate boundaries. None was asked whether an answer existed.

## What the comparisons isolate

The [paired estimates](result.json) use 10,000 document resamples and preserve question counts within documents. Ordered gained 206 and lost 94 answers against Single, a difference of +13.13 percentage points (95% interval +9.20 to +17.12). Against Layout it gained 165 and lost 169 (−4.57 to +3.77 points). Against the first sentence it gained 174 and lost 154 (−1.76 to +6.55). Reversing just the question changed 669 selections. Reversing just the order of candidates changed 87. Sensitivity to a question does not guarantee that a change addresses the intended role.

## Cost and verification

The [three models](../../../../../models/glyph-stream/lines/) together use 4,550 bytes of JSON. Training took 49.33 s including 36.47 s for measurements. All three used one CPU core and peaked together below 1 GiB. In [the transfer run](freeze.json) on 2,023 renderable pages, the average recorded times were 12.61 ms for forming the tape and obtaining keys, 0.764 ms for the original match features, 0.055 ms to apply the three linear rules, and 5.34 ms for protected delivery of the Ordered answer. These separate timers exclude rendering, alternate interventions and logging. They are not a latency estimate for a complete application.

Before opening labels, an [independent implementation](audit.json) enumerated literal runs, checked all 175,008 candidate scores and recovered all 18,512 visual answers, with maximum score disagreement below 1.1 × 10⁻¹⁴. A [second calculation](recount.json) used the original TSV rows and saved scores to derive every ordering and grade, including failures, and reproduced the twelve paired intervals. The aggregate release keeps individual WikiQA words and predictions private.

[Scoring protocol](protocol.md) · [training](../../../../../research/train_ilm_lines.py) · [answer capture](../../../../../research/emit_ilm_lines.py) · [verification](../../../../../research/check_ilm_lines.py) · [grading](../../../../../research/grade_ilm_lines.py) · [recount](../../../../../research/replay_ilm_lines.py)
