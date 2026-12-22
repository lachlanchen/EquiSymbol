# Which edition is this?

We use both original ZIP files and both question files linked from [the EST-VQA release](https://github.com/xinke-wang/EST-VQA/tree/533eb7aad1dbb4610a0179ff8d4135fc19d998ac). The expectation of 5,014 test questions in our [registration](protocol.md) came from Table 2 of [Wang et al.](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_On_the_General_Value_of_Evidence_and_Bilingual_Scene-Text_Visual_CVPR_2020_paper.pdf#page=5). The files available from the research group give a different denominator. Their [updated inventory](https://github.com/xinke-wang/Awesome-Text-VQA) reports the same counts as our direct enumeration.

| Released split | Image records | Questions | English rule | Chinese rule |
|---|---:|---:|---:|---:|
| Training | 17,047 | 19,362 | 8,621 | 10,741 |
| Test | 4,000 | 4,525 | 1,995 | 2,530 |

We retain **all 4,525** released test questions in file order. Each identifier is distinct within its split. Eight test image records have questions in both categories. Language follows the authors' code, which checks for at least one character from U+4E00 through U+9FA5 anywhere in the question. Overall intervals must therefore resample by image across both languages. The comparison is specific to these published files. The publicly available results for a different edition need not be directly comparable.

The count above required only image names, identifiers and questions. This clarification precedes model calls on these inputs and access to held answer and geometry values. We obtained the training and test JSON files with SHA-256 digests `33afbb6067aa774c76e80b9616f9969ee6017dac2c5de732786b546be35d3e16` and `d6922344291a78f7e92f3a443c4cbb8f0f5977f4edd89c6c905c393d78785f97`. The evaluator is pinned at `fc904cfb1a3e6214a0bc3de40a25d1324c16a2064842ff55ca3e509148c66505`. It expects a flat list of questions. Iterate photographs and then their annotations, preserving both orders and each original question identifier. Use a four-corner rectangle in image pixels for each returned glyph.
