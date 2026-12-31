# What an open page has to keep

Keeping the detector's output resolved two of three discrepancies in the [first open-page comparison](../field-sessions/). On the 512 repeated pages, the initial answer matched the earlier single-request record on 511. The condition for replacing the current interface required all 512 matches. **Keep the existing single-request reader.**

[Design](protocol.md) · [Trained reader](../one-field/) · [All counts and costs](result.json) · [Separate comparison](recount.json) · [Verification code](../../../research/retained_field/recount.py) · [Proof and scope](memory.md)

## Which answers changed?

The reader took the same question as text, as unlabelled drawings and as text again. Every one of the 512 pages gave the same visible decision on all three attempts. The previous interactive method also passed that check. A stricter comparison asked whether these decisions agreed with those recorded by the original one-request reader. Agreement requires the camera, stop, status, interval, source locations, spelling, unknown marks and both picture streams to agree. It says nothing about the correctness of the answer.

| Pages | Count | Earlier sessions matching the original | Retained detector matching the original |
| --- | ---: | ---: | ---: |
| DocVQA scans | 256 | 256 | 256 |
| Sans-serif paragraphs | 128 | 128 | 128 |
| Serif paragraphs | 128 | 125 | 127 |
| Total | 512 | 509 | 511 |

Of the 256 paragraph images, 248 went to the line camera. The complete crop tables agreed on all 248. The previous method reproduced its own decisions on all 248 and matched 246 of the original decisions. Using those same locations with the original computation of the question-dependent evidence restored the two differences. Retaining detector states also recovered all 248.

Eight paragraphs went to the scan reader, whose method was unchanged. On one of them the answer now covered a different interval. The current single-request and retained readers agreed on all eight. A separate check of the earlier timing archive found that the three saved passes agree with the saved primary record on every paragraph, including this one. We have not established why this particular scan changed. The [independent check](recount.json) records the address and fields that changed.

## What the reader stores

The [experimental implementation](../../../equisymbol/retained_field.py) keeps the states immediately following visual detection. Each new question can ask about alternative shapes, including a shape the most likely transcription discarded. Storage for the two retained tensors on a line-camera request averaged 261 KiB and reached 565 KiB. These figures omit the source picture and other page state. The [mathematical note](memory.md) derives when two states give identical probabilities on every class. It distinguishes the mean of the class keys from a mean of the values passed on to the language model.

The 21,265,143-parameter system used one RTX 4090 D, one CPU core and zero swap. Preparation, all repeated reads, the diagnostic and the three first-item command checks took 308.4 seconds. All three command outputs matched the archived answers for their pages. Four answers contained unnamed marks. The comparison preserved these marks without requiring a Unicode spelling. No weights changed or new accuracy grades were issued.

Run `python research/retained_field/recount.py` on a workstation with both private archives to recount the visible decisions. Public output contains counts and hashes.
