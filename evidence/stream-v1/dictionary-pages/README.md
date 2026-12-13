# Returning a dictionary entry as an image

With a full unmarked page and an English word, the reader can select the printed explanation and return its original pixels in reading order. A word can be typed, supplied as a picture or transmitted as unnamed glyphs. On two familiar dictionaries the detector found an acceptable explanation for 257 of 332 headings in each of these three conditions. **The volume of roots fell short of the 70% target for typing.** This interface remains experimental.

[What was reserved](internal.md) · [Images and models](architecture.md) · [Requirements](learning.md) · [Results](result.json) · [Independent audit](audit.json) · [CPU replay](deployment.json)

## Which pages?

The [original enrollment](initial.md) found too few pages in the affix volume. That panel was left untouched. A separate internal split of the training inventory supplied 443 training pages (2,671 entries), 74 development pages (366 headings) and 69 assessment pages (332 headings). Each assessed word and page is absent from this study's training. Earlier optical studies used the same books. The result concerns a familiar page design.

For each heading we also asked about a similarly long word on a different page, absent from the page's heading list. The [development decision](decision.json) selects one comparison and one acceptance threshold for both volumes and all input forms. A strict hit requires the correct row and intersection over union of at least 0.5 with the indexed definition. The index sometimes covers only the first line. An exact transcription, a complete explanation and an accurate translation are all separate questions.

| Volume | Typed | Image in another font | Anonymous stream | Incorrect acceptances on missing words |
| --- | ---: | ---: | ---: | ---: |
| Roots | 126/184 | 126/184 | 126/184 | 15/552 |
| Affixes | 131/148 | 131/148 | 131/148 | 8/444 |

Of 996 positive requests, 900 yielded the correct heading location, 771 passed the strict criterion and 717 reached 0.7 overlap. The 771 hits exhaust the acceptable regions that the page locator proposed. When given the annotated heading areas in a separate diagnostic, the matcher selected all 996 correct words. This leaves the geometry of the page as the main source of lost hits.

The fixed equal-distance [letter projection](trained-balanced.json) and the [learned projection](trained-free.json) gave identical strict outcomes. The paired difference was zero, with a 95% interval of zero under page resampling. Errors on absent requests were 23 and 30 respectively. Comparing only raw pixel similarity on the same candidates gave 2 strict hits and 26 false acceptances. The fixed model's gain against this last control was 77.2 percentage points (95% interval 66.7 to 86.8). The 3,456 saved learned parameters amount to only 0.216% of the [locator](trained-locator.json) and word matcher combined. No large parameter saving follows here.

## Inspect the cited region

With the local trained files, use an upright page and a single English word of three to eighteen letters. A word image or a portable glyph stream can replace the word argument.

```sh
pin=b40841003f489e1669ea754dbd31dad6d86e8aca53ee7b5e23e25e22af9a97a6
python -m radial.stream_dictionary page.png --word history --decision "$pin" --out reply
python -m radial.stream_dictionary page.png --drawing query.eqg --decision "$pin" --out second
```

The entry in `answer.json` records the confidence score, cutoff and original coordinates. A refusal returns only this file. A citation also writes `heading.png`, `answer.png` and `answer.eqg`. Reassemble the glyph stream with the recorded boxes to preserve the original line arrangement. These cuts group visible strokes. They can split a letter or combine several. No Unicode label is required for an unrecognized mark.

CPU and GPU inference agreed on acceptance in all 1,992 requests. Of 987 returned regions, 927 were identical on both devices. At least one edge moved by a pixel in the other 60. Within each CPU or GPU response the original pixel contract is exact for the selected coordinates. All six fresh CPU command-line samples reproduced the corresponding stored pixels. Median CPU time for processing one page and the associated batch of requests was 0.206 s. The [new comparison](extent/plan.md) tests separate estimates for short and long entries on other pages.

### Use a local page

On a workstation with the training artifacts, add `--dictionary b40841003f489e1669ea754dbd31dad6d86e8aca53ee7b5e23e25e22af9a97a6` to the [desk](../desk/) command. Open `/dictionary`. The model in this optional view is experimental. Drop or paste an upright page on the left. Type a heading on the right, paste its photograph into the input or select an existing word stream. The model receives the entire page and the query. No caller-supplied box or page identity enters the score.

The outline on the left and the cropped image on the right refer to the same coordinates. The PNG preserves the printed passage. The .eqg file preserves each rectangle in reading order. Use both the stream and the saved JSON record to reconstruct the line breaks. A declined query shows the score when available and produces no answer image. Check the highlighted region before relying on a quotation. The web server accepts local connections only.

[Browser replay](web.json) covers the first assessment page of each volume. Each first heading and its absent control were submitted in all three formats. All six requests for a heading returned the saved region and all six controls were declined. The selected region, visible PNG, download bytes and ordered stream were checked against the page. Median server time including the page reader was 177 ms. The first root example illustrates the limitation of the overlap criterion. The lower edge can cut into the last printed line even when the selected entry is correct.

The initial browser check tried to fetch a local blob, which the page's content policy disallows. The completed check reads the blobs behind the current download links during creation. Neither the serving policy nor the page model changed. Page images and screen captures remain local.
