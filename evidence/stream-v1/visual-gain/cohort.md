# Questions for a selective update

The [source manifest](cohort.json) binds the 3,072 calibration requests in the [sampling plan](sampling.md). They comprise 1,536 translation requests, 512 reading questions, 256 book questions, 192 chart questions, 192 science questions and 384 individual prompts.

The first preparation pass (`354f7cdbda31d07f0ef7ef213cfaa590424c581d81207640dad8b44a8b2d3caa`) incorrectly treated repeat non-translation answer labels as repeated inputs. It rejected all science questions and admitted only two root and two affix entries. That pass failed before writing a roster or running the reader. The correction checks the question and source for overlap. A repeated answer such as “A” is legitimate in different science questions. Both halves of translation pairs remain screened. Every planned group reached its target.

The independent translation panel uses the [official English–Chinese and Chinese–English XML files](https://github.com/wmt-conference/wmt23-news-systems/tree/460aa1ca168816b6438e38d3c4ee6026099a4db4/xml). The [WMT23 general task](https://www2.statmt.org/wmt23/translation-task.html) supplies the domains. Only documents carrying the specified reference contribute.

| Sources | With reference | Segments | Script, length or print exclusions | Duplicate | Earlier normalized field | Included |
|---|---:|---:|---:|---:|---:|---:|
| English | 192 documents | 2,074 | 144 | 3 | 1 | 1,926 |
| Chinese | 179 documents | 1,976 | 170 | 10 | 1 | 1,795 |

All 371 documents retain at least one segment. Both target and source underwent the overlap check. Answers stay in separate local files. The [ordinary question panel](../visual-retention/) and the illustrated review families were excluded from calibration. Earlier use in the original pretrained model cannot be determined from these checks.
