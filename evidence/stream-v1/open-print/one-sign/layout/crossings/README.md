# Keeping an isolated sign intact without swallowing a page

The layout network collapsed five of 490 paragraphs into individual signs. On one such page its confidence was 0.9969. The new reader checks the original pixels before accepting a whole image as a single character. It has one extra scalar threshold and uses the [same 68,889 learned parameters](../fit.json).

```sh
python -m radial.see_glyphs --text 'How did ' --image sign.png \
  --text ' change?' --individual --packet --output my-turn
```

The text and image occupy consecutive positions in one visual input. The reader decides whether to keep the whole picture or crop it. A sign needs no Unicode assignment. The exported pictures can be inspected separately and the packet can be used as the next input. This command prepares the stream. Answer generation is a separate operation.

## Detecting multiple signs

We threshold the full-size picture, count light-to-dark and dark-to-light transitions on each row and column and take the larger of two rounded means over the most active eighth. A value above 19 sends the proposed character back to the page reader. [Calibration](calibration.json) used 14,700 single images from four sources. Only 26 exceeded 19. The [rank calculation](rank.md) explains how this limits extra refusals under exchangeable sampling. It gives no assurance about other image distributions.

The sensor recovered all five earlier paragraphs. It passed the 956 earlier book images to the page reader too. In the separate eight-collection study all 156 original pages and all 156 reduced JPEG views went to page processing. The unchanged classifier alone would have mistaken three originals and six reductions for single signs. No page was discarded for poor legibility. The reduced views represent the same 156 pages.

| New development collection | Singles kept whole | Horizontal pairs mistaken for one | Vertical pairs mistaken for one | Compressed pairs mistaken for one |
|---|---:|---:|---:|---:|
| Hanziyuan | 256/256 | 0/128 | 0/128 | 0/256 |
| OBIMD | 254/256 | 0/128 | 0/128 | 3/256 |
| EvoBC | 248/256 | 0/128 | 0/128 | 2/256 |

The additional check lost no intact single relative to the layout classifier in these three groups. The original collections remain development controls. Source characters and combined views are related observations. The measurements cover 8,230 earlier cases, 3,072 further historical views and 312 book views. All 5,069 direct outputs recovered the original RGBA pixels from the exported formats, including colour under transparent pixels. Decision throughput on one CPU was 928, 1,882 and 40 images per second respectively, before running the page reader or the language model.

## Where the remaining error occurs

The integrated checks replayed 43 mixed inputs and two fresh command-line runs. The first affected paragraph scored 133 transitions and yielded 240 input positions. All 43 streams round-tripped correctly. In the original eight joined examples, however, only three yielded exactly two positions. Correctly sending a picture to segmentation does not guarantee correct boundaries. Similarly, keeping a rare character intact supplies the model with its appearance, without identifying its meaning.

[Protocol](design.md) · [Outputs before grading](freeze.json) · [Full decision](result.json) · [Integrated checks](turns.json) · [Source](../../../../../../radial/stream_sign_sensor.py)
