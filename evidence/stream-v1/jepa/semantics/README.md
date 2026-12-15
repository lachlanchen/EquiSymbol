# Can a small visual reader learn where a language model sees a question matter?

A Chinese question changes the hidden state of a language model as it reads the following passage. Can a reader that sees only printed images learn to predict those changes, then answer the question better? In twelve matched runs the student learned part of the spatial signal. **We found no reliable improvement in answers over a misplaced signal.** The visual reading default stays unchanged.

## A training signal with physical addresses

We used the first 14 blocks and embedding table of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), frozen. For the same passage tokens in the same positions, compare a question with an equal-length neutral token sequence. Average the changes in hidden state at all token offsets covering each printed character. Remove the passage mean and apply a fixed projection from 1,024 dimensions to 64, normalizing each nonzero result. This construction uses no generated answer. Original question and passage tokens reach the teacher during training only. The teacher's original corpus overlap with benchmarks is unknown.

The [alignment](pages.json) covers all 13,620,767 passage positions in 9,608 CMRC and 20,538 DRCD training requests. Multiple coverage contributes 145,280 additional links. Both physical impressions use the same targets. Keeping rotary frequencies at the original precision mattered. On the two [implementation checks](reference.json) the truncated engine matches the reference with zero maximum absolute discrepancy. The [frozen targets](mentor.json) occupy 1,743,458,176 bytes.

Each student starts from the same visual reader. It predicts the image span to return and also makes a 64-coordinate prediction on selected sites. The [four conditions](protocol.md) vary what that second prediction can see and where its gradients go. Hidden sees a missing region and predicts its teacher vector. Moved rotates the target sequence by half a passage. Detached blocks the auxiliary gradient into the reader. Visible sees all the ink. Each gets three matched seeds. All use the ordinary span labels. A 16,704-parameter head is removed after training. Reading uses 381,666 parameters.

## Reading outcomes

Mean exact answers across the three training runs, followed by paired 95% intervals for Hidden minus the named alternative in percentage points. Each of 10,000 bootstrap draws samples whole articles with all related questions, views and runs together. These are previously evaluated benchmarks. The intervals capture sampling variation across articles on these runs.

| Evaluation | Questions | Hidden | Moved | Detached | Visible | vs Moved | vs Detached |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chinese MLQA, one question | 705 | 46.0 | 46.7 | 44.7 | 43.3 | [−0.52, +0.33] | [−0.28, +0.71] |
| Chinese MLQA, mixed print | 650 | 55.7 | 54.0 | 53.7 | 58.3 | [−0.41, +0.92] | [−0.41, +1.08] |
| English MLQA, one question | 498 | 152.7 | 152.0 | 155.0 | 152.3 | [−1.14, +1.41] | [−1.47, +0.54] |
| English MLQA, mixed print | 376 | 135.0 | 134.0 | 136.0 | 130.3 | [−1.06, +1.60] | [−1.68, +1.15] |
| DRCD development, original | 606 | 245.7 | 245.7 | 247.3 | 247.3 | [−0.92, +0.90] | [−1.22, +0.62] |

On the two Chinese MLQA panels, hiding rather than showing the ink gave intervals [−0.14, +0.95] and [−1.28, +0.46]. All four primary lower bounds failed. English, DRCD and the two-question retention criteria passed. Erasing the question reduced Hidden from 46 to 11 mean exact answers and from 55.7 to 8.7. This establishes dependence on the question. Success on two different questions about the same page remained rare. Hidden got both right on 5 of 325 Chinese articles in each run, compared with 6, 5 and 5 under Detached. The DRCD official test was excluded.

## What the prediction learned

On the first four paired training batches we removed the ink at 12,262 sites, holding the mask fixed for every terminal model. Substituting zeros at covered source cells and suppressing the additional layout channels left every probe prediction identical. The following diagnostics average the three runs. Effective rank is the exponential entropy of the eigenvalues of the centered covariance divided by its trace. The 64-dimensional target had effective rank 58.67.

| Condition | Cosine with local target | Cosine with displaced target | Effective rank of predictions |
|---|---:|---:|---:|
| Hidden | .144 | .027 | 3.33 |
| Moved | .018 | .144 | 1.34 |
| Detached | .113 | .057 | 4.40 |
| Visible | .105 | .036 | 8.13 |

The contrast in cosines reversed as intended when we moved the targets. Both kinds of predictor concentrated their outputs in relatively few directions. This training diagnostic cannot identify the cause of the small answer changes. It motivates testing whether the reader can learn which competing addresses belong together, with separate checks of the returned glyphs.

## Cost and checks

The frozen prefix contained 375,815,680 parameters. Target generation took 245.51 seconds, including 69.47 kJ at the board. Six two-GPU jobs each ran two independent students on RTX 4090 D cards. The twelve fits totalled 177,960 optimizer updates, 326,795,920 sampled positions, 4,597.29 GPU seconds and 517.10 kJ. Peak allocated memory per student was 4,147,624,448 bytes. Prediction export took 183.10 seconds and 16.28 kJ. These are cumulative whole-board readings over measured intervals, including any concurrent use. They exclude host and cooling costs. Training seconds sum the individual ranks.

* [Fixed schedule](jobs.json), [fit records](fits/), [complete release](freeze.json) and [cost accounting](account.json). From the project root, `python -m research.ilm_mentor_account` verifies the recorded sums from public inputs.
* The [independent score check](verified.json) inspected 2,587,537,044 legal positions, with all 81,024 decisions reproduced and no top ties. Maximum probability discrepancy was $1.01\times10^{-6}$. Correctness labels and original image identity were checked separately. The first Detached run and the historical Together fit agreed in exact status on 6,733 of 6,752 inputs and returned identical pixels on 6,585. They are different fits. Only the same-run comparisons above enter the decision.
* [Full per-seed scores](result.json) and [independent recount](recount.json) agree on all decisions and all 181 intervals within $6\times10^{-17}$. Each model answered 6,752 requests. Source pages, full raw releases and training states are retained privately.

The [visual teacher experiment](../) and this [training module](../../../../radial/ilm/mentor.py) implement variants of joint embedding prediction. For the original image formulation see [I-JEPA](https://arxiv.org/abs/2301.08243). For the prediction of language representations see [VL-JEPA](https://arxiv.org/abs/2512.10942).
