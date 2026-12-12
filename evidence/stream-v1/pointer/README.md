# A picture as the answer to a question about script

Given one unmarked page and a Chinese or English question, the [reader](../../../radial/stream_drawing.py) returns a sequence of original drawings. It reads the question pixels and compares them with the captions next to the drawings. It never receives the names of these captions. A drawing can come back without a Unicode assignment. The experiment concerns the label printed in this edition. Dating an inscription, explaining its meaning and writing a new character require other evidence.

**On 64 further pages the visual model returned the entire requested sequence on 1,067 of 1,280 trials.** It passed the [prespecified requirements](plan.md). Of 1,140 requests for which at least one answer was present, 946 were fully correct. It declined 121 of 140 requests for an absent form. All 64 pages reached the drawing reader. Original drawing crops, positions and caption annotations are private.

| Question input and candidate keys | Named forms, including absent / 1,152 | Whole column / 128 | All / 1,280 |
|---|---:|---:|---:|
| Typed question rendered to ink, visible captions | **1,002** | 65 | 1,067 |
| Learned table of input characters | 946 | 83 | 1,029 |
| Two input factors per character | 1,005 | 84 | 1,089 |
| Ink, average key by column length and rank | 926 | 65 | 991 |
| Ink, zero keys | 137 | 65 | 202 |
| Ink, shift the captions by one position | 121 | 65 | 186 |
| Ink, reverse key and address together | 1,002 | 65 | 1,067 |
| Printed question, automatic cuts | 918 | 62 | 980 |
| Printed question, read and typeset again | 1,002 | 65 | 1,067 |

There is a strong positional cue. The estimated improvement over the rank control on named forms was 6.60 percentage points (95% interval 1.13 to 12.67). Moving captions relative to drawings cost 76.48 points (73.87 to 78.91). Reversing the order of the key–address pairs left every returned index unchanged. The interval over the ordinary character table was 2.34 to 7.38 points and over the product table −2.86 to 2.26 points. Intervals use 10,000 paired resamples of whole pages within book. The fixed questions are reused across pages. These intervals describe page variation in two familiar books.

## What changed with the question?

* With two requested forms in opposite orders in the two languages, 105 of 128 responses were fully correct. Both orders worked on 44 of 64 pages. Changing the requested name between two distinct present styles changed the answer on 2,632 of 2,638 within-language comparisons. On 512 bilingual single-name pairs the two replies agreed on 400, with both correct on 393.
* The main failure involved extra drawings. Of 128 whole-column requests, 65 emitted one column action, 42 emitted the column action within a two-action sequence, and 21 emitted nothing. Of 1,024 requests for one style, 64 included an unwanted whole-column action. The current frame decoder can mix incompatible response types. A separate sentence-level choice of output type is worth testing.
* The [90 authored questions](../../../research/stream_pointer_questions.py) contain no complete training or development prompt even after case folding and whitespace normalization. They reuse script terminology. Their independent renderings used two different typefaces. The camera transcribed 44 of 45 English and 37 of 45 Chinese lines exactly. Re-rendering the estimated strings recovered the typed decisions even on this finite set of imperfect readings. This condition uses a textual intermediate. The other optical condition retains the physical cuts. Neither tests photographs of handwriting.
* The 64 [new optical pages](sources.json) come from the second edition and supplement of a Chinese character history. Earlier text data include 20 OCR lines from 18 of the pages (297/360 exact on those, 770/920 on the other 46). The remaining two panels, with page numbers held out from the old text fit but used in previous optical comparisons, scored 389/480 and 521/620. Drawings and captions were reviewed by a model with access to the scans, without independent human grading. A position counts when its intersection over union with the reference is at least 0.50. A complete answer additionally requires the right length, multiplicity and order.

## Size, training and transport

The [schedule](schedule.json) exposed each system to 131,072 requests on 67 training pages. Selection used 1,024 other requests on 16 development pages. The primary optical, lookup and product readers have 55,262, 54,782 and 44,462 learned parameters and selected 3,072, 1,024 and 3,072 updates respectively. Their input layers contain 12,336, 11,856 and 1,536 learned entries. The product representation reduces the input table 7.72-fold and the complete question head by 18.8% relative to the lookup model. This change imposes a rank constraint. Equidistance alone supplies no compression. Only the optical head was eligible for adoption. One seed and these queries cannot settle an advantage between encoders.

The shared [camera](../optics/README.md) has 6,923,265 parameters and the [book extension](../book-plates/transfer.md) adds 182,583. Together with the primary question head they use 7,161,110 fitted numbers. The test harness also restored the early 79,524,480-parameter language network. It made no language-model calls. The three fits together took 462.4 s on one CPU core. On the 64 new scans the median camera and binding time was 324 ms. Median typed question times were 5.2 ms in Chinese and 10.4 ms in English, plus 1.38 ms for selection and carrier verification. These costs exclude model restore, reading files and display. Repeated queries shared camera outputs.

All 21,420 arm-by-query paths across the three panels agreed with direct frame maximization. The maximum absolute difference in scores was below 1.07 × 10⁻¹⁴. Scoring reconstructed 43,755 returned cell occurrences from the actual bank and mixed address words, including mistakes, and verified 816 distinct crops against the source. The equivalent coordinates do not make a selection true.

[Protocol](fit.md) · [Question and reference seal](questions.json) · [Training](../../../research/train_stream_drawing.py) · [Weights and costs](fit.json) · [Raw release hashes](freeze.json) · [Scorer](../../../research/grade_stream_drawing.py) · [All counts and intervals](result.json)
