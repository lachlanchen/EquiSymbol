# When the next input is the last picture the model drew

The same visual writer voluntarily stopped on **212 of 256 translation requests** after we changed how it printed its answers. It had stopped on two. Each proposal goes through a fixed spelling reader that selects one of 34,840 training pictures. The resulting pixels are both what the reader sees and what the writer consumes next. The writer still chooses whether to draw a mark, lift a source interval, issue a request or finish. Lifted material keeps its original pixels, even when it cannot be named. This [intervention](design.md) changes the causal input during generation. Cleaning the appearance of a finished page cannot affect a stop already chosen.

We compared three renderings and the [earlier language assistant](../../../exams/) on 8,000 reused requests. No parameter changed. The fourth column of scores replaces the final learned reading with an exact inverse of the training print bank wherever a drawing has a unique name. Ambiguous drawings become unnamed marks. Scores are mean sentence chrF2 on a 0–1 scale, with zero for invalid replies and missing stops. The intervals resample the same translation pairs 10,000 times.

| Target and corpus, 64 each | Original ink | Pixel distance | Address | Address with unique matches | Assistant | Address gain over original, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| English, OPUS | .006 | .012 | .320 | .128 | .579 | .248 to .381 |
| Chinese, OPUS | .000 | .000 | .167 | .143 | .300 | .121 to .219 |
| English, FLORES | .0001 | .004 | .308 | .135 | .514 | .268 to .347 |
| Chinese, FLORES | .000 | .000 | .090 | .078 | .202 | .069 to .114 |

Distance projected each proposal onto the same support as Address and stopped on 4/256. Merely restricting the pictures was insufficient. Address ended 46, 58, 53 and 55 translations in table order, with **two exact matches** in all. The learned interpreter also affects the result. On the 6,976 single-message exams, 5,495 of its 34,875 generated marks had multiple names in the bank. Even among the 29,380 uniquely named prints, the final spelling reader chose a different name 2,928 times. A second reading shares weights with projection and cannot establish legibility to a person.

## What else changed?

The English and Chinese exact counts on XQuAD went from 744/1,190 and 334/1,190 to 744 and 335. MLQA remained at 305 and 81 of 512, respectively. In English and Chinese short arithmetic the scores rose from 272 and 49 of 640 to 283 and 61. On the longer MGSM questions, English declined from 11/250 to 6/250 and Chinese remained at 1/250. Only four illustrated questions located a record, and complete grounded successes remained 2/1,024 against 805 for the assistant. Address met the [criteria](design.md) for an optional writer. Keep the stronger assistant available. Performance on genuinely new translations remains an independent question.

On a single RTX 4090 D, [Address](address/freeze.json) consumed 139.3 s, 14.65 kJ and 656,726,528 peak allocated bytes for both suites. [Distance](distance/freeze.json) consumed 165.3 s, 16.57 kJ and 699,030,016 bytes. These are whole-board counter differences during grouped generation. The later [reading](address/interpretation.json) took another 52.6 s on one CPU. [Paired results](result.json) bind the separate image and reading records. Restricted material and individual replies stay local.
