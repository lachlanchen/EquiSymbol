# When the answer includes a margin

On 96 more [CMRC](../press-cmrc/) articles, 1,738 of 1,842 misplaced centres in the original reader's serif view fell at line ends. In the reduced JPEGs the count was 1,752 of 1,890. Repeated questions contribute twice. Trimming the light paper from the [Flow reader](../glyph-measure/)'s output rectangles raised the number of articles with four correct locations from **25 to 35**. The returned dark ink was the same. The gain locates the quotation more accurately on the source page.

## Two separate answers to the evaluation question

The first measure asks whether every relevant centre lies in the right source cell in order. The second asks whether the returned rectangles contain the right ink. Credit requires both foreground precision and recall of at least 98% against a single complete reference occurrence in the original image. Small but important strokes can escape that check. An article earns credit only when **both questions** succeed in **both** the serif view and its reduced JPEG.

| Camera | All four locations, original 96 | Second 96 | Further 96 | All four ink matches, further 96 | Both locations in justified type, further 96 |
|---|---:|---:|---:|---:|---:|
| Original | 15 | 3 | 5 | 19 | 13 |
| Focus | 24 | 16 | 12 | 32 | 20 |
| Flow | 40 | 25 | 25 | 40 | 39 |
| Crop | 43 | 39 | **35** | 40 | 41 |
| Frame | 50 | 46 | 39 | 39 | 41 |

The [protocol](protocol.md) specifies the first trained seed for use. The paired comparisons average both seeds within each article. The first two cohorts are repeated checks. On the third, Crop gained 10.42 percentage points in location over Flow (95% paired interval 5.21 to 16.67) and zero in ink. Relative to Focus, it gained 24.48 points in location (16.15 to 33.33) and 7.81 in ink (1.04 to 15.10). Relative to Original the differences were 31.77 (22.40 to 41.67) and 21.35 (11.46 to 31.25). The second Crop seed reached 36 and 39 of 96 respectively. The grid route was unchanged. Results describe another panel from an already studied collection. No DRCD test pages entered this trial.

## A page margin still matters

Crop preserves the original neural input and tightens each proposed rectangle afterward. All 5,760 matched proposals retained their interval, question and foreground. Frame removes pale outer paper before the model sees the page and maps the requests back to the source. Adding a light coloured border to the decoded JPEG preserved all 192 relative answers on the further panel with Frame, against 42 with Crop. The latter retained 160 intervals by index, so index comparisons alone miss many changes. Frame had the stronger location score, but its paired ink gain over Focus had a lower limit of −0.52 points. It missed a required condition. Only **Crop with seed one** qualifies for optional application verification. The [geometric argument](geometry.md) gives the conditions for border invariance.

The [output archive receipt](write.json) covers 23,040 calls on one RTX 4090 D in 611.45 s, with 412,275,200 bytes of peak allocated GPU memory and 77.12 kJ of measured whole-board energy. Crop medians for the further 192 requests were 29.45 ms per serif question and 24.20 ms per reduced JPEG. The [seal](seal.json) checks 6,144 previous outputs. An [independent check](check.json) reconstructs all calls, 258,270 measured marks and 54 intervals. See the [source reservation](reservation.json) and [complete results](result.json). Private passage text, answers and the original ink stay local.
