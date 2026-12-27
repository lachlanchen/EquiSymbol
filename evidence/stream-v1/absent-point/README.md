# Where does a reader point when the word disappears?

A picture request such as “show the two forms of this character” ought to become impossible when the character is erased. The [earlier reader](../point-and-read/) sometimes read a neighbouring word instead. Here we trained a second destination for attention, a white margin that contains no printed glyph. The reader learned to find the margin in some cases. It still returned a drawing on **26 of 96** erased Chinese requests. The matched control did this on **18**. The [predeclared test](protocol.md) failed and the public reader stays unchanged.

## A comparison from the same initialization

For each of 32,768 bilingual training frames we photographed two different subject glyphs and the same question with that space left white. Both readers learned where to look in each intact question and how to follow the order of requested captions in all three. Only the candidate received a location label for an erased subject. Each fit used 786,432 photograph exposures, including 524,288 intact ones. A [print-width defect](registration-width.md) was fixed before the first fit. The controlled pair uses the same initialization, presentation order, architecture, decoder and training schedule. Comparison with the released reader also changes the training distribution and budget.

We reserved 48 new pairs of subjects with two forms in common. Each of the 96 subjects appeared in both languages. The reader received both orders of the forms in two typefaces, a request including an unavailable form and an erased question. Both drawings had to reproduce the reference pixels exactly in the requested order, with the right heading and a complete stop. Each entry below counts subjects out of 96. The first two columns require success on **both** orders. The last two count unwanted issues, where fewer is better.

| Question and training | Standard | Damaged serif | Both prints | Erased | Unavailable, standard / serif |
|---|---:|---:|---:|---:|---:|
| Chinese, released | 52 | 52 | 50 | 14 | 1 / 1 |
| Chinese, matched control | 68 | 70 | 66 | 18 | 1 / 0 |
| Chinese, white margin | 65 | 67 | 63 | 26 | 0 / 0 |
| English, released | 96 | 92 | 92 | 0 | 0 / 0 |
| English, matched control | 96 | 92 | 92 | 0 | 0 / 0 |
| English, white margin | 96 | 92 | 92 | 0 | 0 / 0 |

Against the matched control the white margin avoided 10 false issues on erased Chinese questions and introduced 18. The net reduction was −8.3 percentage points (paired 95% interval −22.9 to +6.3). Accuracy on intact standard Chinese requests fell by 3.1 points (−7.3 to 0), crossing the allowed loss of five points. Against the older release that same model gained 13.5 points (+4.2 to +24.0). This improvement cannot be attributed to teaching a missing destination. The intervals resample pairs of subjects under fixed wording. They do not measure variation over arbitrary questions.

The earlier panel gives a different impression. There the new model got both orders on 96 and 93 Chinese subjects in standard and serif print. It still issued on 24 of 192 erased requests. The older questions were known during design. They are a diagnostic.

## What the network learned

For each subject pair and each order, let \(q\) be attention to the last site on an erased question and \(r,t\) its values on the intact pair. A fixed response gives at most \(4/27\) for \(q(1-r)(1-t)\). The [proved bound](attention.md) tests whether the internal response changes in the intended direction. It does not check the drawing. Of the 96 Chinese triples, [30 exceeded the bound](attention.json) under white-margin training and zero did under either control. On 28 of those 30, the reader also answered both intact questions and withheld the drawing after erasure. Across all 96, that joint behaviour occurred 42 times, compared with 56 for the matched control.

The first [new failure after erasure](examples/63-erased/input.png) had contained 封. The control returned nothing. The white-margin model chose 两 and returned [two unrelated forms](examples/63-erased/absence/answer.png). Conversely, on the first [erasure it made safer](examples/3-erased/input.png), its selected heading was 法. One of the requested forms was unavailable. Silence alone gives no evidence of detecting a missing word. [Examples and source credits](examples.json) preserve both cases and the first successes.

## Cost and checks

Each reader has 247,430 fitted scalars. This count excludes the title index, caption references and the illustrated atlas needed to answer a request. Both fits took 8,192 AdamW updates on one RTX 4090 D. The [control](control.json) took 166.47 s and [white margin](absence.json) 161.37 s, with whole-board counter changes of 32.16 and 32.03 kJ. Both reached 7,501,952,000 bytes of peak allocated GPU memory. On one CPU core the median complete times after the first call of 1,536 new photos were 57.49 and 56.67 ms. The earlier release took 57.34 ms. None of these measurements includes free language generation.

The [joint seal](sealed.json) precedes the [grades](result.json) and [independent recount](recount.json) of 7,680 calls and 16 intervals. The three readers returned the same drawings when the rows of the atlas were rearranged. Removing the captions prevented all returns. The [source and code](../../../research/absent_point/) and [both fitted states](../../../models/glyph-stream/absent-point/) accompany the measurements.
