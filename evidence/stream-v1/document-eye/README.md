# Finding answer marks in complete screenshots

On 256 Chinese search pages the trained reader returned marks whose transcriptions reached **0.569 ordered character F1**, up from 0.196 for the earlier interval reader. The strongest evidence for the new model is that the right marks depend on both inputs. Keeping the page and replacing the question cut the score to 0.172. Keeping the question and replacing the image cut it to 0.052. The model still missed the complete normalized reference 241 times.

The page reader can use several parts of a page. Restricting the same model to one continuous run in reading order cost 0.031 ordered F1 (paired 95% interval 0.017 to 0.045) and 0.045 in F1 on the source positions (0.030 to 0.061). It also **gained two complete matches** under that restriction. A gain in average coverage can coexist with a loss of complete answers.

[Using the reader](../../../docs/document-reader.md) · [Input selection](protocol.md) · [Learning and decisions](reading.md) · [Measured scores](result.json) · [Independent calculation](recount.json)

## Where the answer lies

We used the locations supplied by the camera in all conditions. The inherited reader could choose one interval. The new model estimated a page-wide distribution. For a one-run control it scored consecutive positions with that same distribution. The other controls changed either the loss, the answer-length decision, the question or the page. Lexical scores use the independently named letters of the emitted crops. We kept the original pixel selections even when the optical transcription failed.

| Selection | Ordered F1 | Address F1 | Normalized exact | Literal exact |
| --- | ---: | ---: | ---: | ---: |
| Transfer, one interval | .196 | .106 | 6 | 6 |
| Field, several regions | .566 | .524 | 14 | 12 |
| Predict, several regions | .569 | .525 | 15 | 11 |
| Predict, one region | .538 | .480 | 17 | 12 |
| Predict, mean length | .560 | .517 | 12 | 8 |
| Predict, threshold | .487 | .454 | 14 | 10 |
| Predict, question replaced | .172 | .116 | 1 | 1 |
| Predict, page replaced | .052 | — | 0 | 0 |

All counts are out of 256. In 91 questions the publisher provided more than one part of an answer. Predict selected disjoint positions on 193 questions, with a median of 73 selected marks. We assigned zero address credit when the original page was absent. Ordered F1 uses the longest common subsequence after NFKC, lowercasing and removal of nonalphanumeric characters, with twice its length divided by the sum of the two lengths. This character score differs from the original collection's token score. Address F1 compares selected sites to all annotated answer sites, counting unmatched targets as misses.

In 10,000 paired draws of whole questions the ordered F1 gain over Transfer was .373 [.330, .415]. Gains over the wrong question and wrong page were .397 [.355, .439] and .516 [.480, .554]. Predict's extra learning term contributed .003 [−.016, .022] relative to Field. Its answer-length features gained .008 [−.001, .018] in address F1 over plugging in mean length. Neither additional advantage cleared its [decision rule](reading.md). The intervals describe individual comparisons within this development sample and omit variation across fits. There is no evidence here of a general advantage for masked prediction.

The camera paired 495,789 of 547,440 detections to 562,564 valid annotated centres (F1 .893). Among 494,474 aligned marks with a known visual identity, 82.3% had the correct highest-scoring direction. Classifying the isolated delivered rectangles gave 80.2% on those same positions. Of 36,739 annotated foreground positions, 1,991 lacked an aligned detection. Returning original ink can preserve a name or number even when the classifier reads it incorrectly.

The [first archive](write.json) and [pixel verification](seal.json) cover 3,328 selections across all 13 conditions. All original and donor images and ordered RGB crops were checked before grading. The [second calculation](recount.json) recovered all 3,328 decisions and 65 intervals. A complete selection can still be wrong.

## What entered training

We used [Qi and colleagues’ DuReadervis collection](https://aclanthology.org/2022.findings-acl.105/) to ask questions about one whole screenshot at a time. The [source rule](protocol.md) excluded four training records whose image bytes had a development counterpart. The remaining 11,105 questions covered 11,081 training image IDs and 11,073 distinct image files by content. Five development questions overlapped the earlier DuReader course. We also passed over two out-of-bounds images and four repeats. The [reservation](reservation.json) fixed 256 distinct questions, photos and URLs without using answer content for selection. The text and image material are private. Exposure during pretraining is unknown.

Training the [camera](retina.md) and training the reader were separate operations. We fitted a centre detector and a small classifier that attaches up to five possible visual identities to each mark. For the reader we scanned all 11,081 allowed images. The camera [returned 21,207,063 sites](streams.json) and reached the 8,192-site limit on 33 pages. On 129 questions no detected site aligned with a positive training label. We kept those questions. At inference the reader gets the pixels and the pictured question. It receives no OCR, answer keys or boxes from the source collection.

[Field](field.json) and [Predict](predict.json) each took 16,374 updates. Each model saw the same questions four times, twice with annotated coordinates and twice with the photograph-derived stream. Both started with the same weights in their shared blocks and saw the same hidden groups of four marks. Both estimate which sites belong in the answer and how that depends on the answer's length. A set of selected sites can omit the words between two parts of an answer. The [decision rule](../visual-overlap/) approximates expected overlap on a grid of answer lengths.

Predict also learned to recover the hidden contextual states of a fixed full-view teacher. This follows the representation-prediction idea in [I-JEPA](https://arxiv.org/abs/2301.08243). Here the teacher incorporates clean visual identities from the annotations when available, and both fits use answer supervision. The teacher (84,434,690 stored entries) and the additional 592,512 predictor parameters serve only in training. Field updated 80,324,657 parameters and Predict updated 80,917,169. The [packaged reader](package.json), including both optical networks, has 81,932,350 parameters plus 6,832,885 buffer elements. Its five model files total 356,175,278 bytes. The respective fits took 883 and 1,116 seconds on one RTX 4090 D. The board meter registered 260 and 328 kJ during those intervals. These measurements exclude optical preparation and do not measure wall power.
