# Reopening an illustrated page

[Source sets](population.md) · [Original choices and costs](inputs.json) · [Book interface](../../../equisymbol/book_composer.py) · [Reconstruction](../../../research/glyph_composition/articles.py)

A reader locates a span in the picture of a question. An index looks up those shapes by their exact spelling and returns at most one record. The writer receives its pictures, its text as marks and the pictured question. A missing record supplies no answer. The writer may also read a supplied record directly.

The CPU reader reproduced all 1,024 earlier span boundaries, title images and lookup outcomes. It opened 917 records, including 864 correct ones. In 107 cases it opened none. The largest change in either of the top two reported probabilities was 0.000242. The complete comparison retains the earlier choices, including all misses. This is an input check. Answer quality requires [a separate test](questions.md).

| Comparison | Requests | Nonempty inputs | Input marks | Longest |
|---|---:|---:|---:|---:|
| Newly selected historical forms in two arrangements | 1,024 | 1,024 | 1,194,640 | 1,681 |
| Dictionary development exercises | 2,048 | 2,048 | 1,295,456 | 1,684 |
| Earlier titles with the record supplied or retrieved | 2,048 | 1,941 | 2,128,538 | 1,723 |

Every nonempty input fits within 4,096 marks. Constructing and checking all three cohorts took 953.68 seconds on a single CPU core with a peak of 1,914,777,600 bytes and no swap. Of this time 827.79 seconds went to the 1,024 visits, including the cost of rendering each opened record.

The fixed optical encoder has 908,352 parameters, the projection 132,480 and the title reader 8,688. With the [strip writer](surface.md) the total is 2,566,486. An installation that already loads the same camera and projection adds 1,525,654. The interface checks object identity before counting shared weights. Three literal masks and the catalogue are additional data. The searchable records occupy 212,910,080 bytes and their pictures another 110,539,648 bytes. Parameter counts alone do not describe either storage or response time.
