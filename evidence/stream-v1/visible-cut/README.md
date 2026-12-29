# Return the selected strokes to the application

A researcher comparing two editions can store a proposed answer as the actual sequence of marks on the page. The same sequence can be another request, even when the system has no spelling for the marks. In the browser, choose **Quote a Chinese passage**. The [client example](../../../docs/ilm-client.md#copy-an-answer-in-its-original-glyphs) shows how to send the marked passage back to the reader. The model selects a span whenever reading succeeds. A returned quote does not establish that a passage answers the question.

## What changes when the boundaries are given?

The reader already has a sequence of ink cells for a typed passage, a list of native token IDs, or a stream of pictures. For these inputs it looks at the centre of each normalized cell, including blank addresses, and passes one visual vector per mark to the contextual reader. Given a page picture it uses the existing optical detector instead. The model scores the possible spans. The application copies the original cells, with their sizes and colour, from the selected half-open interval. A text projection is available only by slicing the caller's text or the spelling of supplied token IDs. The answer preview and the highlighted page let a reader inspect the result.

The registration used a **previously evaluated** set of 96 Chinese Wikipedia articles from CMRC development, two different questions per passage, with typed questions throughout. A hit requires the exact annotated location. Support counts questions whose entire annotated interval survives in the input marks. The same fixed model served every request.

| Passage | Supported of 192 | Exact of 192 | Both of 96 | Median time on one CPU core |
|---|---:|---:|---:|---:|
| Typed | 192 | 135 | 51 | 981 ms |
| Token IDs | 192 | 135 | 51 | 982 ms |
| Unlabelled glyph stream | 192 | 135 | 51 | 868 ms |
| Grid picture | 191 | 135 | 51 | 788 ms |
| Proportional type | 110 | 76 | 21 | 733 ms |
| JPEG | 116 | 75 | 19 | 740 ms |

All 192 answers and intervals agreed across the first three inputs. All 1,152 answers passed source and output pixel checks. Against the [original reader](../press-cmrc/) one typed article gained both answers and one lost that status. The paired change was zero, with a 95% interval from −3.13 to +3.13 percentage points over 10,000 article resamples. No picture pair changed status. The difference the user can rely on is the return of the original cells. Accuracy on this collection did not improve. For example, the model still missed 57 locations even with every typed glyph available. Reading the six forms took 989.7 s on one CPU core, with a 1.24 GiB process-group peak and zero swap. The browser transport was outside the clock.

## Evidence

The [plan](protocol.md) fixes the input forms and acceptance tests. [Generation](write.json), [output verification](seal.json) and [scoring](result.json) bind the original files and retain the clocks and paired comparisons. The [reader](../../../equisymbol/document_eye/highlight.py) and [test procedure](../../../research/visible_cut/) work with the locally installed checkpoint and corpus. The passages and raw benchmark replies remain local.
