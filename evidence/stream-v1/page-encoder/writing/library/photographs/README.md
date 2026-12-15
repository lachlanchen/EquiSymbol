# Seeing a title and opening its page

In **1,692 of 2,048** typeset questions the correct title image was somewhere on the matched stream. The question reader opened the right record only **584** times. Raw crops alone opened none. A discrepancy of a few pixels can put the correct drawing outside a dictionary indexed by exact printed form.

## Reading two aligned streams

Each measured cell keeps the original rectangle on the source image. A second stream can use the [compact visual encoder](../../../../ilm/distribution/readers/documents/alphabet/relations/) to take the nearest printed form for each unambiguous match. The same pointer reads either stream. A selection can be traced back to the original rectangle, even if the optical choice was wrong. Dictionary membership plays no part in choosing or correcting the address.

We [printed](sources.json) the 1,024 earlier questions at 32 pixels with ordinary advances in two Noto CJK SC faces. Each image is a plain PNG. Only the renderer and the optical path are new. The questions have been used before. The [protocol](protocol.md) sets a minimum of 75% correct and a positive lower interval against the raw crops in every group. The [comparison](result.json) failed the accuracy condition in all four. The lens remains optional. No matched stream reproduced every cell of an entire question. No handwritten or perspective-distorted images entered this test.

| Face | Question | Typed | Title present | Correct page | 95% interval for gain in points | Alternate cut |
|---|---|---:|---:|---:|---:|---:|
| Sans | English | 512 | 496 | 281 | 49.2–60.5 | 67 |
| Sans | Chinese | 422 | 373 | 107 | 16.2–25.6 | 4 |
| Serif | English | 512 | 479 | 131 | 20.3–30.9 | 60 |
| Serif | Chinese | 422 | 344 | 65 | 8.8–16.8 | 5 |

Each count is out of 512. Intervals use 10,000 paired resamples of the question families. The primary layout is the phase cut. The alternate is the rate cut. A wrong occurrence of the same shape can open the right page, so a page hit alone cannot establish localization.

## Where the position was lost

An [independent reconstruction](recount.json) followed the [location rule](diagnostic.md) on all archived decisions. For the 1,920 pages where the subject occurred once, a crop was clean when it captured at least 98% of the subject’s darkness and at least 98% of the darkness in the crop belonged to the subject. The subject was rendered separately at the original coordinates for this measurement. The model never received that rendering.

- 1,219 pages had a clean crop. The matching pass put the right form on that crop on 1,200 pages.
- The pointer selected a clean crop alone 359 times. Only 357 paths went through all three steps and opened the right page.
- The 227 other hits include cases with a repeated subject or an imperfect cut. They remain in the primary count.

A free crop with a good match still has to function as part of a question. The next [line reader](lines/sources.md) learns the location of every glyph, including spaces, and retains both measured and canonical streams. It uses a different browser renderer as a transfer check.

## Serving cost

On one CPU the [eight fresh calls](replay.json) and 40 warm calls on the first English and Chinese screens reproduced the archived choices and crops. Fresh raw calls took 1.46–1.70 s and matched calls 10.31–11.60 s. Building the reference vectors took 9.73 s in the shared process. Warm per-screen medians ranged from 156 to 238 ms for raw and 174 to 285 ms for matched inputs. These measurements include locating the document. They exclude writing an answer.

The [freeze](freeze.json) identifies the programs and sealed inputs for the complete run. The command below creates an evidence directory for a local image with the optional visual match. Retain the original image to audit the result.

```sh
python -m equisymbol.edition --image question.png --match --locate-only \
    --dictionary "$HOME/Downloads/EquiSymbol-Dictionary" --output reading
```
