# Reading the question and knowing when to stop

[Protocol](protocol.md) · [Sources and training](method.md) · [Loss and proof](distinguish.md) · [Results](result.json) · [Independent recount](recount.json)

We asked each question four ways. An English science question could ask for a choice label alone or the label and its full wording. A Chinese maths question could ask for a number alone or for working followed by the number on a separate line. We asked both in ordinary writing and in print. A problem counts only if **all four replies** are correct, complete and in the requested form.

| Collection and requirement | Starting reader | Ordinary continuation | Extra penalty |
|---|---:|---:|---:|
| OpenBookQA, all four /500 | 35 | 272 | 273 |
| Correct initial label in all four /500 | 270 | 274 | 275 |
| Correct format in all four /500 | 63 | 493 | 494 |
| CMATH development, all four /600 | 0 | 67 | 50 |
| Correct last numerical match in all four /600 | 201 | 176 | 173 |
| Correct format in all four /600 | 1 | 290 | 264 |

The extra penalty acts just where the two responses should diverge. Each update sees the right prefix, then penalises the reciprocal probability of the intended action across all four views. At evaluation the model must write its own prefix. No one supplies the right answer or chooses its length.

Ordinary training gained 239 science problems and lost two against the starting model, a gain of 47.4 percentage points (paired 95% interval 43.0 to 51.8). The corresponding gain on arithmetic was 11.2 points (8.7 to 13.8). The extra penalty gained one net science problem relative to ordinary training (−0.4 to 1.0 points) and lost 17 arithmetic problems (−4.5 to −1.3). **All three readers failed to answer every version of even one of the 60 problems with six distractors each.**

Matching the final numeric substring ignores the surrounding words. A correct numeral can occur in an incorrect argument. The stricter test requires digits and an operation in the preceding work on extended responses, but does not check the derivation. Thirty-one development references, one of the 60 originals and six distractor references lie outside the registered decimal notation. They stay in the denominators as misses. On the 485 science questions without a detected match in previous materials the four-way counts were 32, 262 and 263. Training of the underlying Qwen3-VL-2B-Instruct may have included public test material.

## What happened to the other tasks?

| Prior test | Starting reader | Ordinary | Extra penalty |
|---|---:|---:|---:|
| ARC Challenge, typed /1,170 | 410 | 956 | 955 |
| Same questions printed | 833 | 890 | 888 |
| MGSM Chinese, typed /250 | 139 | 114 | 112 |
| Same questions printed | 19 | 66 | 68 |
| IFEval strict, typed /64 | 30 | 30 | 28 |
| Same questions printed | 23 | 24 | 22 |
| Both questions about a pictured passage /256 | 77 | 73 | 71 |
| Both questions about a dictionary entry /64 | 39 | 36 | 37 |

Both continuations missed the limit of a two-point loss on any earlier test. Ordinary training crossed it on typed arithmetic and dictionary entries. The extra penalty also crossed it on typed instruction following and pictured passages. Translation losses stayed within the limit. The original reader remains in use. An improvement in the form of an answer can mask a loss of arithmetic accuracy.

## Computation

The shared [preparation](projection.json) and [frozen prefix](prefix.json) took 232.6 and 274.3 seconds. Each continuation trained 6,225,920 parameters on one RTX 4090 D in 1,536 updates. The [ordinary fit](regular.json) took 294.9 seconds in its training loop and the [penalised fit](fork.json) 298.5 seconds, with peak allocations of 8.34 GiB. Both used 4,096 questions in four presentations and 8,192 earlier requests for rehearsal.

The [joint freeze](freeze.json) binds 18,240 new replies and 12,476 replays on the earlier tasks. It covers every visible answer, even a cap or a wrong symbol. The [second calculation](../../../research/parallel_reading/recount.py) rechecked all 18,240 complete-answer grades against the publishers, all twelve paired intervals on the four full collections and all 26 retention differences. It used stored individual grades on the earlier tasks. Raw material, weights and individual replies stay local.
