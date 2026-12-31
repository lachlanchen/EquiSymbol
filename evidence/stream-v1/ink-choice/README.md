# Let the size of the strokes survive the thumbnail

A 13,521-parameter visual classifier chose which of two readers would answer a question about a page. On 1,056 **previously measured** image requests it returned 685 exact answers, compared with 617 from the earlier classifier and 613 from running Qwen3-VL-2B-Instruct on every request. It avoided 428 calls to the larger reader and used 17.2% less GPU board energy. The gain came almost entirely from English passage screenshots.

[Plan](protocol.md) · [Training](fit.json) · [Requests and costs](emit.json) · [Packet checks](seal.json) · [Results](result.json) · [Independent recount](check.json) · [Prospective transfer test](../unread-print/)

## What the classifier sees

A thumbnail preserves paragraph layout but can turn a line of letters into a gray stripe. Alongside the 96 × 96 thumbnail we placed four close views of the marks. Each is 24 pixels high and 96 pixels wide. We use the amount of ink along each axis to choose lines and horizontal positions. We measure contrast from the paper colour, including on dark backgrounds.

The classifier sees only the page. It has no question, file name, candidate answer or list of languages. It learned from 1,024 English paragraphs, 1,024 Chinese paragraphs and 2,048 scans. The English paragraphs were assigned to Lines, the other pictures to the larger reader. The assignments are a training hypothesis. They give no information about the correctness of a particular answer. The training images are drawn from 2,048 document families. All three fits ran for 20 passes. Preparing the materials and fitting all three took 213.4 seconds in one serial job. The final two-view photo classifier used 1,280 optimizer steps. Its weights occupy 54,812 bytes.

### Repeating the page comparison

These are stopped exact replies after compatibility normalization, case folding and removal of whitespace. An answer in the wrong script, a truncated generation or a misplaced number does not earn credit.

| Workload | Asked | Lines | 2B | Old layout | New labels | Contrast | Two views | Calls to Lines that supplied the reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two screenshots | 384 | 245 | 168 | 213 | 198 | 214 | 237 | 301 |
| Printed news and reviews | 256 | 79 | 122 | 84 | 105 | 105 | 125 | 127 |
| Document scans | 256 | 8 | 221 | 220 | 221 | 220 | 221 | 0 |
| Other pictures | 160 | 6 | 102 | 100 | 100 | 99 | 102 | 0 |
| **All** | **1,056** | **338** | **613** | **617** | **624** | **638** | **685** | **428** |

The old [layout decision](../reading-switch/) sent 114 of the 128 Chinese paragraphs to Lines. The new labels alone reduced that number to 61. Applying that classifier to the paper-relative thumbnail is the contrast control. The two-view classifier assigned all 128 Chinese pictures to the companion and 127 of 128 English news and review pictures to Lines. The two-view input changes both training and measurement, so the last difference cannot isolate a single cause. The labels and contrast controls use the fixed readers' outputs. All three primary methods, including the two-view choice, ran independently. The recomputed choices and candidate outputs agreed on all 1,056 requests. The fixed readers reproduced their original replies.

Against always calling 2B, the new choice gained 113 answers and lost 41. The difference was +6.82 percentage points (95% paired interval +4.17 to +9.47). Grouping by a wider subject gave +4.11 to +9.57. Against always calling Lines it gained 368 and lost 21 (+32.86 points, +30.59 to +35.13). Whole documents are resampled within each workload. Carrying over only the better answer on each trial would give 747. That reference requires knowing the answer. On the two screenshot inputs, where Lines alone was best, the choice lost eight net answers. On scans it matched the companion by sending every request there. Expect different savings when the workload changes.

| Resident reader | Whole pass, s | GPU board kJ | Median request, ms | 95th percentile, ms |
| --- | ---: | ---: | ---: | ---: |
| Lines | 115.70 | 10.71 | 27.2 | 626.9 |
| 2B | 337.19 | 77.42 | 163.5 | 871.4 |
| Two views | 286.26 | 64.10 | 89.2 | 890.1 |

The mean saving in elapsed time was 15.1%. Long requests still took up to several times the median. The run used one 4090 D, one host core and zero swap. Both readers remained available in memory. The two experiment selectors together with 32,165,390 Lines parameters and 2,127,532,032 companion parameters total 2,159,724,464. Peak allocated GPU storage was 5,444,215,296 bytes. The service keeps the photo selector alone alongside the readers. Skipping calls saves work, while the second model still has to fit. The counter covers the GPU board, excluding the host.

### An important exception for direct glyphs

On the other question about each printed paragraph we supplied the native glyph stream directly. Lines returned 83 English and 45 Chinese exact answers. The learned decision returned 83 and 41. It sent all English inputs to Lines and 127 of 128 Chinese inputs to the companion, as trained. It nevertheless lost four correct answers. When the supplied marks were already separated, the smaller reader could use them more effectively. This comparison changes the question as well as the interface, so it cannot estimate the effect of recognition alone.

The optional workstation command [`ilm-view --auto`](../../../tools/ilm-view) uses the trained **photo** choice. Direct text, IDs and explicitly framed glyph streams go to Lines. The default `ilm-view` remains the native reader. The [client](../../../equisymbol/view_cli.py) names the actual reader and saves the original crops when the native answer selects a passage. Companion answers are generated and rendered into glyphs without a source location. The original image addresses, questions and replies stay local.
