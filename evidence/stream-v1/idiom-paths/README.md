# Reading a missing expression in two directions

[Try the reader](#read-a-line) · [Registered comparison](protocol.md) · [Why two full views suffice](theory.md) · [Lean audit](proof.json) · [All counts and intervals](assess.json) · [Independent recount](recount.json)

A phrase can be familiar yet wrong in its sentence. We asked a visual reader to recover a missing four-character expression from ten alternatives in the Chinese [ChID competition](https://aclanthology.org/P19-1075/). We gave it pictures of up to thirty marks on either side of a gap. All four characters stayed open initially. We then compared the images of complete answers. This tests visual language prediction with supplied choices and marked locations. The model received no ChID instruction or examples for training.

## A path through the missing marks

For every possible answer, fill the cells once from the left and once from the right. Add the change in log odds for the inserted glyph relative to the mark for an empty cell. Average the two totals. Subtract what that same candidate would score on a blank page. We call this score **Bridge**. It measures support from the neighbouring marks over and above support within the expression.

The analogy with work along a path is exact for the conditionals of a positive joint distribution. The log ratios telescope. On our trained model the two directions differed by an average of 4.62 and 4.57 natural log units on the two sans serif sets. So the order matters. Bridge is a comparison score only. The [formal proof](../../../research/formal/IdiomPaths.lean) distinguishes the identity under a joint law from a computational shortcut that does hold for these networks.

In one direction each position sees the filled left half and the empty right half. In the opposite direction it sees the converse. We can take those halves from the complete and empty passes. For ten options, eleven paired passes replace eighty. Including the extra heads for the comparison methods, the estimate falls by a factor of 7.22 in multiply–accumulates. On one RTX 4090 D the median speed ratio was **7.12 to 7.45** over eight conditions. All decisions matched on the [timed subset](measure.json). These are warm scores for identical prepared inputs, with five alternating timing pairs. They exclude the camera, file access and language-model training.

## What helped

The figures below count correct independent choices. Grouped assignment is a separate decision. Each of the ten candidates is then allowed at most once per original group.

| Score | Development, 23,011 | Out, 27,704 |
|---|---:|---:|
| No neighbours | 2,453 | 3,013 |
| Neighbours of a different gap | 2,428 | 2,903 |
| Filled, the other three marks visible | 2,943 | 3,700 |
| Open, the other three marks hidden | 3,272 | 4,292 |
| Filled minus its isolated score | 3,589 | 4,611 |
| Open minus its isolated score | 3,399 | 4,283 |
| Both directions, without subtraction | 3,252 | 4,103 |
| Forward with subtraction | 3,375 | 4,221 |
| Reverse with subtraction | 3,536 | 4,526 |
| **Bridge** | **3,711** | **4,754** |
| Bridge, permuted alphabet | 3,712 | 4,628 |
| Bridge, serif | 3,724 | 4,809 |
| Bridge, serif and permuted | 3,717 | 4,599 |

The first ten rows use the assigned sans serif reader. Comparing Bridge with exchanged context gave gains of **5.58 percentage points** on Development (95% interval 5.04 to 6.13) and **6.68** on Out (6.18 to 7.20). Against the centred Filled score the gains shrank to **0.53** (0.06 to 1.00) and **0.52** (0.09 to 0.94). We resampled whole competition groups 10,000 times, 3,218 and 3,754 respectively. These are individual paired intervals. The registered comparisons for use of context and for the method passed on both printings. Accuracy is still only 16–17% against 10% under uniform choice.

**Glyph assignment remains unresolved.** Both models use visual input, trained with either the ordinary assignment or a fixed permutation of character pictures. Only the serif Out comparison had an interval strictly above zero (+0.76, 0.29 to 1.23). This design does not compare pixels with a conventional token reader.

**Enforcing distinct choices changed the ordering.** No reference group used the same option twice. Enforcing the rule raised Bridge to 4,222 and 5,625. The uncentred two-direction score then did better at 4,283 and 5,673. Bridge recovered every gap in three development groups and no Out groups under the constraint. Independently it recovered no whole groups.

The [source screen](material.json) flagged seven and 36 groups with a training match of at least 24 characters. Outside those groups Bridge had 3,699/22,959 and 4,703/27,440 correct answers. Across the splits 82 encoded contexts were shared per face. Some characters had no identity in the reader's alphabet, including part of 381 and 449 options in sans serif. No ten-option group contained indistinguishable answer choices in that encoding. We kept every gap. The [joint prediction freeze](seal.json) preceded answer access. The [second calculation](recount.json) reproduced all 480 intervals.

## Read a line

Follow the [small CPU installation](../surprising-ink/README.md). The application needs no training documents or protected choices. Use a new directory for each reply.

```sh
python -m equisymbol.read_phrase --text '这笔贷款在工厂最缺资金的时候送到，真是□□□□。' \
  --choices 雪中送炭 一举两得 画蛇添足 半途而废 锦上添花 小题大做 画龙点睛 入乡随俗 熟能生巧 亡羊补牢 \
  --out loan
```

[![The loan arrives while the factory is short of cash. The model calls it an extra embellishment.](examples/01/text/answer.png)](examples/01/text/answer.eqg)

[![A performance improves an already excellent exhibition. The same phrase now fits.](examples/02/text/answer.png)](examples/02/text/answer.eqg)

The [first two authored checks](requests.json) received the same answer, 锦上添花. The loan coming when the factory most needed it calls for 雪中送炭, timely help. The second answer fits. The reader got **2/10** checks right on each of five inputs, typed, token IDs, saved marks, rendered image and serif image. These pictures use the given layout. Unconstrained photographs and handwriting were outside this trial. Each picture links to the complete returned packet. See [all inputs](examples/) and [CPU checks](service.json), including missed choices and their ranks.

The [competition edition and identifiers](edition.json) trace the assessment to [Zheng et al.](https://aclanthology.org/P19-1075/) via the [released data](https://huggingface.co/datasets/thu-coai/chid/tree/47ad8022d369233bea2f4a8112268f9a9a039a43/competition). The ten installation examples above were written separately. Public measurements contain no competition passages or individual answers.
