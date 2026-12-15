# A match between two glyphs can still give the wrong answer

A 20,608-parameter visual matcher helped a small reader answer English questions in a different typeface. The test required a gain in both English and Chinese. It failed in Chinese. Even in English, the comparison with raw pixel similarity remained inconclusive.

## Test

The [source reservation](reservation.json) fixes 124 English and 176 Chinese article families. The question stays as first printed. We changed the passage print and preserved its character positions. For Chinese we added a view with reversible changes of form where available. This changed 6,550 positions. The 776 inputs include repeated views of the same 300 questions. Neither the question nor the passage supplied a text string to the reader.

The [matcher](check.md) learned from 4,194,304 presentations of isolated shapes. It keeps existing pixel matches and can add links when two marks are each other's closest match with cosine at least 0.65 and both margins at least 0.05. The links affect the account of repeated sequences. They never repaint the passage. An answer must return the correct interval and the **actual displayed pixels**, including any changed forms.

## Exact answers

| Passage | Questions | Exact links | Learned | Cosine | Shuffled | Original links | Large | Large + learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English, original | 124 | 32 | 32 | 31 | 32 | 32 | 55 | 55 |
| English, new typeface | 124 | 3 | 10 | 6 | 5 | 10 | 50 | 46 |
| Chinese, original | 176 | 5 | 5 | 6 | 5 | 5 | 16 | 16 |
| Chinese, new typeface | 176 | 0 | 1 | 2 | 1 | 1 | 10 | 15 |
| Chinese, new typeface and form | 176 | 0 | 0 | 0 | 0 | 3 | 11 | 12 |
| Every accepted answer includes a change of form | 112 | 0 | 0 | 0 | 0 | 1 | 9 | 9 |

The final row is a subset of the previous one. The first five models share the frozen 381,666-parameter [reader](../). The fifth comparison gives the original relation between positions before changing the print. This information would be unavailable for a photograph alone. The last two columns use a separate, 40,566,178-parameter reader. The shuffled control rotates the added partners, retaining existing exact matches.

On the changed English print, the new links recovered eight answers and lost one against exact links, a gain of 5.65 percentage points (paired 95% interval 1.61 to 10.48). They gained five against the shuffle with no losses (0.81 to 8.06 points). Against cosine they gained five and lost one (0.00 to 7.26 points). All intervals use 10,000 paired resamples.

For Chinese in a different typeface the matcher reached 0.925 F1 on question-to-passage character correspondences. It gained one answer over exact comparison and gave no net gain over shuffled links. With changes of form, correspondence F1 was 0.844. It gave zero exact answers. Even the original links recovered just three. The experiment leaves open how the model uses the visual content of the matched marks and the surrounding passage. It gives no basis to switch the default reader.

## Cost

[Training](fit.json) took 8,192 steps in 16.87 s on one RTX 4090 D. The additional weights occupied 82,728 bytes. [Unbatched CPU playback](cpu.json) compared 381,666 parameters with 402,274. Dividing the median of three measured passes by 776 gives 3.16 ms per question with exact comparison and 3.53 ms with learned links. One warm-up and three measured passes on both routes matched all 6,208 addresses and answer images recorded for the corresponding route. Scores can differ slightly across hardware.

[Study design](design.md) · [Output record](freeze.json) · [Results](result.json) · [Individual scores](scores.jsonl.gz) · [Recount of 42 totals, 54 contrasts and CPU replies](recount.json)
