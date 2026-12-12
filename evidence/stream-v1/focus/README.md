# How much evidence survives a short context?

The 4,272-parameter [reader](../../../radial/stream_focus.py) predicts a location in a long glyph stream. It keeps one contiguous region of at most 640 model symbols. The input and the original coordinates of the excerpt remain available. No questions were answered in this experiment.

| Source | Families | Questions | First | Last | Overlap | Weighted | Learned | Learned with another question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SQuAD 1.1, English | 48 | 768 | 88 | 56 | 468 | 566 | 676 | 68 |
| DuReader, Chinese development | 140 | 140 | 78 | 46 | 77 | 74 | 82 | 42 |
| Search subset | 53 | 53 | 38 | 9 | 39 | 35 | 34 | 14 |
| Community subset | 87 | 87 | 40 | 37 | 38 | 39 | 48 | 28 |
| DuReader, small training-file holdout | 8 | 8 | 7 | 1 | 6 | 5 | 5 | 2 |

The counts require complete containment of the annotated span at its original position. Counting the same words anywhere in the region gives 689 and 85 learned successes on the two larger panels. SQuAD paragraphs from the same article were joined in their supplied order, with possible gaps. DuReader supplied one selected web document per question. The tasks and length distributions differ. Earlier readers have seen these development releases.

Relative to reading the beginning, the learned selector gained 609 and lost 21 questions in English. The gain averaged over articles was 76.56 percentage points (paired 95% interval 72.27 to 80.60). It gained 28 and lost 24 in Chinese, a difference of 2.86 points (−7.14 to 12.86). With the page fixed, exchanging questions reduced coverage by 79.17 and 28.57 points. Query sensitivity alone cannot justify displacing a good opening paragraph. **Neither the learned reader nor the weighted control passed the bilingual deployment criterion.** This release stays experimental.

Training on 8,192 examples took 192 s including feature construction. Epoch seven was chosen on 610 separate internal questions. The saved model occupies 18,112 bytes. Median selection after tokenization on one CPU took 20.46 ms in English and 3.12 ms in Chinese. All 916 short controls passed unchanged, with median time 26 µs.

[Registration](../focus-plan.md) · [Chinese eligibility](../focus-external-plan.md) · [Training rule](training-plan.md) · [Input inventory](sources.json) · [Chinese development](official.json) · [Fit](fit.json) · [Window freeze](windows.json) · [All estimates](result.json) · [Separate containment replay](verification.json)

The [recount](../../../research/verify_stream_focus.py) read all 6,412 private excerpts, checked their original text hashes and symbol boundaries, reconstructed 49 paired intervals and reran all seven routes on the first source of each panel. The private ledger includes source text and response spans. Only aggregate evidence and hashes are distributed.
