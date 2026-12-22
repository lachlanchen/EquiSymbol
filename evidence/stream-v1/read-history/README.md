# Asking for the history of a character

[First complete series, 守](examples/00-en-early/) · [First incomplete series, 厂](examples/01-en-late/) · [How the heading is read](../surprising-ink/) · [Comparison fixed before use](protocol.md)

A picture of a question is sufficient. The reader locates the character, looks for that heading in a specified illustrated edition, reads the captions and returns the actual marks. A small neural network or an optional general vision model decides which end to show first. This answers a request to **show the forms in order**. Historical explanations and dating require other evidence.

From the project root with [the reader dependencies](../../../requirements-reader.txt), the typefaces listed in the [glyph installation](../surprising-ink/) and the Commons edition, run

```sh
python -m equisymbol.read_history --text '想看一下守字的演变，请把年代最晚的写法放在开头。' --out local-forms
python -m equisymbol.read_history --serve --port 8199
```

Open the printed local address during the second command. The default is local CPU reading. The optional `--policy deferred --device 0 --folder /path/to/Qwen3-VL-8B-Instruct` uses the original [vision model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) for order alone. The heading and drawings always come from the smaller system and the selected edition. Type a request or give `--glyphs`, `--image` or `--tokens` a saved input. Use a fresh output directory. Read the original source and licence for each illustration in `reply.json`. The reusable answer is `answer.eqg`.

## When the direction matters

| Asked first | Local order | One presentation | Four presentations |
|---|---:|---:|---:|
| Book, English earliest | 70 | 57 | 84 |
| Book, English latest | 83 | 112 | 101 |
| Book, Chinese earliest | 58 | 80 | 89 |
| Book, Chinese latest | 59 | 102 | 99 |
| **Book total of 488** | **270** | **351** | **373** |
| Commons, English earliest | 19 | 26 | 29 |
| Commons, English latest | 30 | 30 | 27 |
| Commons, Chinese earliest | 18 | 27 | 27 |
| Commons, Chinese latest | 23 | 30 | 29 |
| **Commons total of 128** | **90** | **113** | **112** |

Every count requires all original drawings, in the requested order, with the correct stop. The book comparison reuses 122 headings and their original questions. Another 488 requests had no matching entry. All three methods identified 479 of those missing entries by name and never supplied a picture there. The Commons comparison uses 32 other selections from the public edition, with new constructed questions. Prior exposure to an illustration is possible. There are four requests per heading. The smaller reader and the four presentations completed all four for 12 and 56 book entries and for 8 and 22 Commons entries, respectively.

Against local order, four readings of the same picture with exchanged labels and line positions gained 123 book answers and lost 20. On Commons the counts were 32 and 10. Paired 95% intervals for the changes were 16.8 to 25.4 and 9.4 to 25.0 percentage points by heading, or 11.0 to 30.8 and 3.9 to 32.0 by phrasing. One Commons direction lost three answers. The [criteria](protocol.md) therefore leave the two policies selectable. The four presentations also lack a consistent advantage over one.

### Original public responses

| Request | Earliest first | Latest first |
|---|---|---|
| 守, Chinese, deferred order | ![Oldest first](examples/00-zh-early/deferred/image/answer.png) | ![Newest first](examples/00-zh-late/deferred/image/answer.png) |
| 厂, English, deferred order | ![Correct direction](examples/01-en-early/deferred/image/answer.png) | ![Wrong direction](examples/01-en-late/deferred/image/answer.png) |

For 厂 the English questions differ in which form should appear **last**. Both replies begin with the oldest. See the [first](examples/01-en-early/deferred/image/reply.json) and [second](examples/01-en-late/deferred/image/reply.json) source records. All marks in these examples are public-domain Commons drawings. In the first series, text, pictured input, token IDs and direct glyphs returned identical answer packets within each policy for each request.

The CPU reader has 23,660,542 parameters. With the optional reader this becomes 8,789,934,019. The [application check](service.json) measured 5.12 and 21.21 seconds to load and 29.12 and 29.92 seconds total for the two separate sessions of 20 requests each, including setup, input preparation and verification. The [joint evaluation](emit.json) shares work across conditions and uses archived book headings. It cannot establish a standalone speed ratio.

[Source roster](source.json) · [Output seal](seal.json) · [All outcomes](grade.json) · [Independent recount](recount.json) · [Implementation](../../../equisymbol/visual_dialogue/history_reader.py)
