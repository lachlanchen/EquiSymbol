# How often can one paragraph test both long and short answers?

The [source census](census.json) found ample English training material for a length study. The paired evaluation falls short in both languages.

| Collection | Questions | All supplied readings long | Long and within one window | Pages with both lengths |
| --- | ---: | ---: | ---: | ---: |
| English SQuAD 1.1 training | 87,599 | 1,694 | 1,227 | 850 |
| English SQuAD 1.1 development | 10,570 | 17 | 9 | 9 |
| Chinese CMRC 2018 training | 10,142 | 62 | 60 | 60 |
| Chinese CMRC 2018 development | 3,219 | 0 | 0 | 0 |

A question is long when **every** supplied answer covers more than 96 source characters and each supplied offset reproduces the exact answer text. A window fits the full original question and paragraph in 960 cells at one mark per character, before checking font availability. The last column counts distinct paragraphs with a long question and a separate short-answer question, both within this limit. The [count](../../../../../research/count_reopened_pages.py) excluded 21 training questions and 176 development questions with at least one inconsistent offset in CMRC. English development had 215 questions with both short and long accepted wordings. They do not require the longer one.

Neither language reached the [specified minimum](census.md) of 512 training and 24 development paragraphs. We therefore did not run the planned comparison of two answer lengths within each paragraph. Evaluating whole evidence sentences is a different question. It requires a dataset with explicit sentence judgments.
