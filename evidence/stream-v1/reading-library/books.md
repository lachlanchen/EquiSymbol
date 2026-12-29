# What happens when the collection is a real book?

A question about a word origin can have a short answer in a very long book. In [nine reference books](editions.json) the vision and language writer gave the expected answer **70 times in 72** when shown the chosen reference page. With the [photograph reader](README.md) finding its own page in the right book, only **16 of 72** answers had both the expected wording and the nominated page. A separate lookup test explains the size of the problem. In one dictionary every request, across 128 words and eight questions, opened the very same page.

## Finding the page

We rendered every page of the nine PDFs, including front matter, 5,657 pages in all. The native 81.93M reader supplied 5,410,805 estimated marks with 24,282,567 possible readings. The search head was trained only on the earlier Chinese photograph task. No PDF text, book title feature or entry index entered the ranker. These [optical directories](books.json) occupy 97,818,556 bytes. Restoring their entries and repeating each query reproduced the physical addresses and the complete ranking for all five methods.

A printed English headword referred to one indexed page. We counted that address even if the word occurs elsewhere. The old entry locators themselves may contain mistakes. The independent question panel used eight [prescribed interior pages per volume](application.md) with a short question and answer written from each visible page before ranking. A model wrote and checked the items. There was no independent human adjudication. The readings concern these particular works and the writer's previous exposure to them is unknown.

| Search method | English entry, first / 384 | Entry, first ten | Full question, first / 72 | Question, first ten |
| --- | ---: | ---: | ---: | ---: |
| Single marks | 19 | 86 | 16 | 31 |
| Single marks and adjacent pairs | 111 | 240 | 18 | 33 |
| Learned, leading reading only | 0 | 3 | 14 | 24 |
| Learned, unordered | 0 | 2 | 11 | 20 |
| Learned, all features | 0 | 1 | 16 | 37 |

The full score put one page first on all 136 requests to *Word Origins* and one page first throughout the root dictionary. In the affix dictionary it opened just two distinct pages. Its fitted terms include a negative weight on log page length and several negative weights on matches. The direction of an individual weight does not identify the cause. The [fixed adjacent-pair result](book-result.json) establishes useful information in the same observations despite failure of the transfer.

## Answering the question

Each row in the table counts complete normalized exact answers. For the first column of counts the model also needs the stipulated source. We asked the local [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) writer with the learned Ink update to read the picture of the question alongside each page. We used the wide page view. The control is the next nominated page of that book, wrapping to the first. The English group consists of English vocabulary books with some Chinese explanations.

| Books | Questions | Right page and answer | Answer on chosen page | Answer given right page | Answer given next page |
| --- | ---: | ---: | ---: | ---: | ---: |
| English vocabulary | 32 | 1 | 4 | 30 | 2 |
| Chinese characters | 40 | 15 | 18 | 40 | 3 |
| All | 72 | 16 | 22 | 70 | 5 |

The 16 retrieved reference pages all yielded the expected answer. Six further answers matched despite a different address. The wrong-page control also elicited five matches, so correct wording alone is insufficient evidence for a citation. The search and answer test failed the [majority criterion](application.md) in both groups. These results do not measure an ability to write a reliable explanation or to infer an etymology.

The first openings and index construction occupied 464.3 seconds. Searching each directory twice and checking the results took another 778.5 seconds on a single CPU core. The [answer run](book-write.json) issued 200 calls for 216 comparisons, reusing identical requests within a question. The median call took 1.94 seconds and the 95th percentile 7.19 seconds. This timing mixes search plus writing with reading a supplied page. The index and answer jobs took 1,251 and 639 seconds overall and used 102.6 and 89.9 kJ on the RTX 4090 D board over the measured intervals, excluding other system components. Each used one CPU core and zero swap. The books, source images, references and personal answers remain local.

[Question addresses](questions.json) · [Directory and restore](../../../research/reading_library/whole.py) · [Response generation](../../../research/reading_library/desk.py) · [Scoring](../../../research/reading_library/book_result.py)
