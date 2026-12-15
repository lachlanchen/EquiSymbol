# Locate a heading and a year in a printed encyclopedia

On dense pages, the [optional local spacing estimate](../../../evidence/stream-v1/ilm/book/biography/texture/) recovered 78 more test question pairs with the same weights. It is available from the source checkout. Version 0.1.0 uses the earlier camera.

Give the reader a full upright page and a question. It can return two visual answers in the requested order, or refuse either field. The reader learned from 673 training pages. It is a specialist for illustrated reference work, with its current evidence restricted to biographies in one edition. [See the full comparison](../../../evidence/stream-v1/ilm/book/biography/pairs/).

**Use familiar phrasing.** “Find the year for X.” returned both fields in order for 273 of 315 test people, with the full given name and surname in place of X. “When was X born?” failed for every test person. The English wording determines whether the model gives the year first. Inspect the pixels before relying on either answer.

## Run on a local page

Install the [Python kit](../../../evidence/stream-v1/ilm/distribution/) and Torch. Use Node 22 and the original page image, rendered at about 1,600 pixels across. Download [independent.safetensors](independent.safetensors) separately. The wheel does not bundle these 319,120 bytes.

```sh
python -m equisymbol.read_pairs --model independent.safetensors \
  --sha256 7a4f31ab5dde1b994dc6f78b42c8005763ade49c2e097549c2c2220c9cd61703 \
  --camera adjusted-phase --independent \
  --source-image page.png --question "Find the year for $PERSON." \
  --output year
```

Set `PERSON` to the subject's full name. For the opposite request use `"Find the name for $PERSON."`. Other evaluated forms include `"书中${PERSON}的年份是什么？"` and `"书中${PERSON}的姓名是什么？"`. The model receives all the question glyphs. It has no special syntax for names, dates or role switches. It accepts at most 80 question cells.

A successful return contains `answer.png` and `companion.png` with the unmodified source crops, HTML strips and protected address packets. Look in `reply.json` for the position of each strip, its marginal, the probability assigned to refusal, and the original locations. An absent answer has no image. A probability is not a calibrated accuracy estimate.

Two independently trained models each have 79,170 parameters. This file contains only the independent fit, the [selected reference](../../../evidence/stream-v1/ilm/book/biography/pairs/result.json). Use the explicit independent decoder. The 34,276-parameter camera and print layer are separate. The [deployment check](../../../evidence/stream-v1/ilm/book/biography/pairs/installation.json) used the first enrolled page of each split with no eligibility filtering, a fresh command and all 32 questions for the first person on a cached page. Across the 66 requests, including repeats, both decisions always matched the archived GPU run. All 18 returned strips on the first development page had identical PNG bytes. The reader refused every field on the first test page, including real entries. This verifies execution and preserves a visible limitation. The private pages and names are not distributed.
