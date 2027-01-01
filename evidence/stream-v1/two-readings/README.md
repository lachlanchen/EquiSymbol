# One question across two pages

Start `ilm-across` on the training workstation. Give the reader two short English passages in order. Ask one question. It reads page one, prints an answer and puts the marks of that answer in front of its reading of the original question. Page two receives the resulting strip. You can select either reading to inspect its own evidence, save a paragraph PNG, or reuse its EQG packet. If the first answer is missing or the new question exceeds 256 marks, the reader stops after the first call. The first answer alone never counts as a final answer.

The local app uses **Carry**. On [256 new printed questions](../crossed-lessons/) that reader gave 160 correct first replies, 122 correct final replies and 83 with both right. The test supplied the pages and their order. The reader can choose a plausible name and then answer about the wrong person. Check both passages before relying on the result.

## A shared page with two possible years

The reader selected Charles Dickens for *Oliver Twist* and Robert Louis Stevenson for *Treasure Island*. Both runs saw the same second page. Its first date, 1850, answers the second question. The first question requires the later date on the page, 1812.

| Book | Fields | First reply | Final reply | Both match? |
| --- | --- | --- | --- | --- |
| [Oliver Twist](reader/desktop/type0/first.png) | Words | [Charles Dickens](reader/desktop/type0/first-paragraph.png) | [1812](reader/desktop/type0/second-paragraph.png) | Both |
| [Oliver Twist](reader/desktop/print0/first.png) | Pictures | [Charles Dickens](reader/desktop/print0/first-paragraph.png) | [1812](reader/desktop/print0/second-paragraph.png) | Both |
| [Oliver Twist](reader/desktop/ink0/first.png) | EQG | [Charles Dickens](reader/desktop/ink0/first-paragraph.png) | [1812](reader/desktop/ink0/second-paragraph.png) | Both |
| [Treasure Island](reader/desktop/type1/first.png) | Words | [Robert Louis Stevenson](reader/desktop/type1/first-paragraph.png) | [1850](reader/desktop/type1/second-paragraph.png) | Both |
| [Treasure Island](reader/desktop/print1/first.png) | Pictures | [Robert Louis Stevenson](reader/desktop/print1/first-paragraph.png) | [1850](reader/desktop/print1/second-paragraph.png) | Both |
| [Treasure Island](reader/desktop/ink1/first.png) | EQG | [Robert Louis Stevenson](reader/desktop/ink1/first-paragraph.png) | [1850](reader/desktop/ink1/second-paragraph.png) | Both |

* *Oliver Twist* · [first page](reader/desktop/print0/page-1.png) · [second page](reader/desktop/print0/page-2.png) · [question](reader/desktop/print0/question.png) · [first EQG](reader/desktop/print0/first.eqg) · [second EQG](reader/desktop/print0/second.eqg)
* *Treasure Island* · [first page](reader/desktop/print1/page-1.png) · [second page](reader/desktop/print1/page-2.png) · [question](reader/desktop/print1/question.png) · [first EQG](reader/desktop/print1/first.eqg) · [second EQG](reader/desktop/print1/second.eqg)

The [notes, questions, references and sources](books.json) use the [Charles Dickens Museum](https://dickensmuseum.com/pages/about-us), [Charles Dickens' Birthplace Museum](https://charlesdickensbirthplace.co.uk/how-charles-dickens-came-to-be-born-portsmouth/) and two accounts by the [University of Edinburgh](https://www.ed.ac.uk/about/people/plaques/stevenson) [alumni service](https://alumni.ed.ac.uk/services/notable-alumni/alumni-in-history/robert-louis-stevenson). These examples were written for the application check. Repeating them across input types or screen sizes adds no independent evidence of accuracy.

## Run a reading from files

In the project directory choose a new output folder. A single process uses one CPU core, the local neural reader and its own optical front end. These commands use the trained files on the workstation. Run only one reader at a time.

```bash
p=evidence/stream-v1/two-readings/reader/desktop/print0
tools/ilm-across ask --first-file "$p/page-1.png" --second-file "$p/page-2.png" \
  --question-file "$p/question.png" --out two-pages
```

Each field can also use text, for instance `--question "In what year was the author of Oliver Twist born?"`. A file may contain a picture, a native EQG strip, an indexed PNG, UTF-8 text in a .txt file or native IDs in JSON. For a trusted local PDF, select a page with `--first-number` or `--second-number` starting at one. The reader sees a raster. Use a short horizontal column. The two images above use clean type.

```python
from pathlib import Path
from equisymbol.day.across_run import Reader

folder = Path("evidence/stream-v1/two-readings/reader/desktop/print0")
reader = Reader()
pair = reader.ask(folder / "page-1.png", folder / "page-2.png", folder / "question.png")
pair.save("my-reading")
if pair.answer is not None:
    print(len(pair.answer), "marks")
    if pair.answer.text is not None:
        print(pair.answer.text)
```

In the output folder, open `first/answer.png` and `second/question.png` to see the carried strip. The second question begins with the first answer and one space. The original glyphs remain available in EQG even when a spelling is unavailable. Each completed reading has a record and the available source intervals. The folder also contains `handoff.json` with the packet digests and the position of the inserted answer. A declined reading has no answer file. Inspect the output before sharing it, since the folder includes your source passages.

## Checks

[Protocol](protocol.md) · [Browser](reader/result.json) · [File and Python interfaces](export.json)

The desktop and phone layouts ran locally under Chromium with the same CPU model. They returned the same actions, locations and packets on all 14 requests per layout. Eight were the first eight printed requests in the held study, including the model's errors. Every step matched the earlier run. The reader passed a first reply into a second question on 8 of those eight. The other six requests per layout were the book examples.

Both fresh terminal runs on the pictured notes agreed with the browser, including the returned answer pixels. The [separate Python replay](../../../research/two_readings/export.py) verified both exported folders (84 files below the two sets of readings), repeated the eight held requests and checked direct text, images, physical glyphs, EQG and 4 readings from reloaded inputs. No private passage or identified held answer is included in these examples.

The red underlines in the original-page view flag marks whose stored representation changes when the reader recognizes the print. They can cover a line of correctly recognized words. Check the green selection on the original page.
