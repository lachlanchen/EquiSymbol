# From a pictured question to the historical forms of a character

[Question design](protocol.md) · [Selection](sources.json) · [Method](method.md) · [Certified search](bounds.md) · [Scores](result.json) · [Second count](recount.json) · [Local browser](desk.json)

A reader sees a photograph of a question in English or Chinese. It has to identify the subject, open its entry and return every historical drawing in the requested order. For 40 of 128 additional characters the 8B reader with both changes answered all four questions correctly. It returned 300 complete sequences on 512 individual requests.

## What comes from the book

The book supplies 12,328 illustrated single-character headings. Its labelled stages define the order. Every reply retains the exact source regions, which may contain marks without a Unicode name. We check each region and the final stop. A successful sequence indicates that the reader found and arranged the right material. It does not independently date an object or reconstruct a missing form.

The questions were written for this task, then rendered with varying type and optical disturbance. Reused means the same pictures of questions used for a smaller [earlier reader](../reading-intention/). New covers other entries and differently worded questions, again in both languages and both directions. Pretraining exposure is unknown.

## Three decisions

1. **Heading.** Free accepts the first unassisted name when it ends correctly. Pool adds probabilities of different spellings that lead to the same visible character and then stop. Its bound certified 510 of 512 new decisions under the recorded probability law. Among these, 360 were correct. The bound addresses search error alone.
2. **Order.** Cross combines two line orders and two assignments of the labels to the directions. This can cancel an additive preference for a line or label. Both combines Pool with Cross. All these decisions use one 8B backbone. A question enters it through the image.
3. **Illustrations.** A separate caption reader selects and sorts the original rows. Hidden retains Both and obscures the captions. Earlier uses a different backbone and decision method, so a gain over Earlier has more than one possible cause.

Set | Rule | Heading | Order | Reply | EN | 中文 | All four | Both gain by entry | Both gain by wording
---|---|---:|---:|---:|---:|---:|---:|---:|---:
Reused | Earlier | 460 | 434 | 397 | 86 | 77 | **56** | 8.59 (−1.56 to 18.75) | 8.59 (−6.25 to 25.00)
Reused | Free | 364 | 478 | 340 | 68 | 85 | **60** | 5.47 (−0.78 to 11.72) | 5.47 (−3.13 to 14.06)
Reused | Pool | 384 | 478 | 360 | 71 | 91 | **64** | 2.34 (−2.34 to 7.81) | 2.34 (−5.47 to 10.94)
Reused | Cross | 364 | 476 | 341 | 76 | 78 | **63** | 3.13 (0.78 to 6.25) | 3.13 (0.78 to 5.47)
Reused | Both | 384 | 476 | 361 | 79 | 84 | **67** | — | —
Reused | Hidden | 384 | 476 | 0 | 0 | 0 | **0** | 52.34 (43.75 to 60.94) | 52.34 (38.28 to 64.84)
New | Free | 332 | 444 | 284 | 49 | 67 | **40** | 0.00 (−5.47 to 5.47) | 0.00 (−8.59 to 7.03)
New | Pool | 360 | 444 | 308 | 50 | 75 | **42** | −1.56 (−6.25 to 2.34) | −1.56 (−9.38 to 4.69)
New | Cross | 332 | 432 | 277 | 46 | 69 | **38** | 1.56 (−1.56 to 4.69) | 1.56 (−1.56 to 4.69)
New | Both | 360 | 432 | 300 | 47 | 77 | **40** | — | —
New | Hidden | 360 | 432 | 0 | 0 | 0 | **0** | 31.25 (23.44 to 39.06) | 31.25 (16.41 to 46.88)

Heading, Order and Reply count individual questions, out of 512 and 512. EN and 中文 require two correct directions for one heading in a language. The last three columns use the four-reply outcome. We report percentage points with 95% intervals, resampling character families or whole wording groups. These two sources of variation address different populations. The registered decision uses families.

The combined system did not meet all four requirements for the illustrated task. On new entries the change attributable to Pool with Cross held fixed was 1.56 (−1.56 to 4.69) points. The change attributable to Cross with Pool held fixed was −1.56 (−6.25 to 2.34) points. Hiding the labels gave a difference of 31.25 (23.44 to 39.06) points in favour of visible labels. Full clocks by operation appear in the [measurements](result.json).

## What if the character is missing?

The five local checks for 日 returned the six correct drawings, including both orders. For 水 the installed edition had no entry. Both the typed and photographed requests nevertheless returned three illustrations from a different entry. The name search can certify a winner among the available headings even when the requested heading is absent. Check the returned heading before using any illustration. Treat this version as an experimental reader.

## Reading on the workstation

This feature needs the [local illustrated edition](../visual-library/) and a full checkout. Source pages, question images and original picture replies stay on the local machine. The public [8B application](../shared-reader/) also runs without the edition. Close other copies before starting the browser.

```bash
python -m equisymbol.sightline_model --serve --drawings
```

To write a reply to a folder, stop the server and pass a question directly.

```bash
python -m equisymbol.sightline_model --drawings \
  --text 'Show me the historical forms of 日 from the earliest to the latest.' \
  --out sun
```

The [browser check](desk.md) includes a missing character. The [first attempt](desk-check.md) failed in the checker. The second checks the same requests and an additional illustrated character. Its [record](desk.json) distinguishes reading through the four input routes from the correctness of the sequences. The command explicitly requests pictures. Use ordinary conversation for a general explanation.
