# Moving beyond the scripts in the question set

The [image reader](../) learned to answer English and Chinese questions. Can it follow a question printed in another language? On 265 further articles in [MLQA](https://aclanthology.org/2020.acl-main.653/) it recovered just **16 of 530 answers**, and both answers to one Vietnamese article. Every answer came from the corresponding printed page. Availability of a script in the input layer is only the first requirement for reading it.

[Study design](protocol.md) · [Admission and exclusions](enrollment.md) · [Sealed sources](roster.json) · [Output record](freeze.json) · [Results](result.json)

## What was recovered

Each cell shows exact individual answers followed by articles with both questions right. The two comparison readers started from random page weights. Fast used a higher learning rate in those layers. The last column kept the page and removed the question ink and its repeat cues. Every article had two questions.

| Language | Questions | Pretrained | Random | Fast | Erased |
|---|---:|---:|---:|---:|---:|
| Arabic | 110 | 2 / 0 | 3 / 0 | 0 / 0 | 0 / 0 |
| German | 90 | 4 / 0 | 5 / 0 | 9 / 0 | 0 / 0 |
| Spanish | 96 | 3 / 0 | 5 / 0 | 8 / 0 | 0 / 0 |
| Hindi | 128 | 0 / 0 | 5 / 0 | 1 / 0 | 0 / 0 |
| Vietnamese | 106 | 7 / 1 | 8 / 0 | 13 / 2 | 0 / 0 |

All five collections had enough articles for the comparison. German and Vietnamese showed a positive lower paired bound over question erasure on single answers. No language met the two comparisons on both questions. The material is too small to order these languages by difficulty. The digit and image alphabets may include examples of their writing, and the broader pretraining material may contain their text.

## Page boundaries

[The shaping layer](print/) preserves a cluster when one drawn form covers several source characters. It keeps the logical order for questioning and the original ink for return. Eligibility required unambiguous boundaries for the reference intervals. The experiment does not cover the excluded cases. Stored answers, scores and original text stay on the research host.

In the [exposure check](sensitivity.json), 26 of the original 188 English articles and 15 of 325 Chinese articles shared a run of at least 47 retained characters with the pretraining corpus. Excluding those articles, the pretrained page reader and the native language reader both answered 164 of 324 English questions correctly, with 41 and 40 complete pairs. In Chinese they answered 63 and 140 of 620 questions correctly, with 4 and 23 complete pairs. These are results on an earlier comparison set. The run check cannot detect every kind of exposure.

[Generation](../../../../../research/emit_stream_shaped.py) · [Evaluation](../../../../../research/grade_stream_shaped.py) · [Study of the original articles](../../../../../research/score_stream_page_overlap.py)
