# From print to handwriting with an alphabet of pictures

On 55,514 STUST observations, a 310,224-weight visual encoder trained on printed Chinese returned the right printed address 33,346 times (60.07%). A frozen 406,957,056-weight Qwen3-VL visual extractor returned it 11,767 times (21.20%) with centering of its visual features before cosine search. The smaller system was 33.98 times faster on the warm batch test. It missed the [registered](protocol.md) hundredfold throughput criterion. Matching isolated shapes leaves reading order, meaning, question answering and free writing untested.

## What transfers

The user supplies a pictured reference for each position. None of the systems receives an alphabetic name, a candidate spelling, a neighbouring character or a transcription during lookup. Each query is a single normalized ink mask. A match points back to an original picture. Resolving that address to the test label is a separate scoring step. This lets the *same* encoder search alphabets with different contents. It also means that obtaining a plausible picture alone cannot establish the identity of an unfamiliar mark.

One uses one Noto Sans CJK SC regular picture for each of 20,975 identities. Many retains the same positions, averaging and normalizing 158,409 reference embeddings across the original training typefaces. Many costs extra work when building the index. There is no handwritten enrolment. The [print experiment](../) supplies the three terminal encoders for seed 604223. Detached learns to match printed impressions, stopping the masked prediction gradient at the encoder. Predict propagates the aligned hidden-target loss. Moved propagates a displaced control. Qwen3-VL-2B-Instruct receives the same mask enlarged to 64 pixels and contributes features from visual stages 17 and 23. We also score the uncentered Qwen features as a sensitivity check. There is no language decoder or prompt in these measurements.

| Representation | One correct | One top five | Equal character % | Many correct | Many top five | One on transfer |
|---|---:|---:|---:|---:|---:|---:|
| Centered ink | 557 | 1,402 | 1.03 | 1,103 | 2,617 | 115 |
| Detached | 33,346 | 46,279 | 60.22 | 35,017 | 47,039 | 6,348 |
| Predict | 29,928 | 43,602 | 54.10 | 31,415 | 44,524 | 5,657 |
| Moved | 33,390 | 45,971 | 60.28 | 35,220 | 46,924 | 6,446 |
| Qwen, centered | 11,767 | 19,990 | 21.46 | 13,838 | 22,160 | 2,298 |
| Qwen, uncentered | 13,926 | 23,545 | 25.40 | — | — | 2,727 |

The transfer column covers 10,718 observations of 2,527 identities withheld from print fitting and calibration. Each still has its printed reference at lookup time. The primary set has 13,063 character identities, six writer IDs and eight observations whose answer is outside the bank. No primary query mask equals a training or gallery mask. The [original test](../../../handwriting/recognition/stust/inventory.md) has been used in prior work. No STUST image or grade enters optimization, threshold selection, a release bank or product selection here. All 55,531 records are accounted for, including six empty masks. Across the complete file Detached and centered Qwen give 33,348 and 11,768 One hits. The [results](result.json) include every stratum and the 17 observations outside the primary screen.

## Comparison on the same hands

Detached gained 24,410 answers and lost 2,831 relative to centered Qwen on One. The 38.87 percentage point difference has 95% paired intervals of 38.25 to 39.47 by character and 38.18 to 39.57 by writer. Within transfer the difference is 37.79 points, with intervals 36.37 to 39.19 and 36.76 to 38.98 respectively. The two resamplings treat whole characters or whole writer IDs as clusters. Six IDs give a limited picture of variation between writers. Detached accuracy ranges from 44.0% to 71.5% by writer.

Adding reference views to Detached gained 4,125 and lost 2,454 answers (+3.01 points, intervals 2.68 to 3.34 and 2.46 to 3.38). Propagating the aligned prediction gradient lost 8,972 and gained 5,554 against Detached on One (−6.16 points, intervals −6.64 to −5.66 and −7.28 to −4.91). The loss also holds relative to Moved. This particular masked prediction task hurts optical transfer. The test covers one training seed and one method of pooling a general visual model. The language model's ability to interpret text in context remains outside this comparison.

## Whole lookup costs

| RTX 4090 D measurement | [Detached](runs/detached.json) | [Qwen](runs/qwen.json) |
|---|---:|---:|
| Float32 keys, bytes | 10,739,200 | 343,654,400 |
| Query vector, bytes | 512 | 16,384 |
| Restore, seconds | 0.0085 | 5.9263 |
| Construct One, seconds | 0.3545 | 3.1271 |
| Construct additional bank, seconds | 0.5176 | 23.6881 |
| Encode 55,525 queries, seconds | 0.1578 | 8.3041 |
| Warm 2,048 queries in groups of 256, ms | 9.45 | 321.01 |
| Warm 64 individual requests, ms | 25.64 | 780.10 |
| Complete successful worker, seconds | 6.213 | 62.090 |
| Peak CUDA allocation, GiB | 0.390 | 6.292 |

The [joint timing record](freeze.json) compares 1,311.82 times fewer visual parameters, a 655.91-fold weight-byte ratio and 96.62-fold ratio of weights plus keys. These are array sizes. Raw gallery pictures, centering vector, program dependencies, model file metadata and working memory are separate. Timings include feature extraction and maximum search, with the key table and unscaled masks already on device. Medians cover five synchronized passes. Detached batch time ranged from 5.84 to 9.57 ms. The single-request panel gave a 30.42-fold ratio. [Preparing](preparation.json) photographs and reference masks took 58.95 s on one CPU including validation. Complete workers also recheck inputs, build banks and record predictions. A [failed first Qwen attempt](batches.md) took a further 46.68 s. The successful run kept the final cropped batch at full width to avoid a numerical difference in the printed mean. The [follow-up](graph/protocol.md) compares recorded execution on both systems separately.

## Reproduction and limits

See the [source, exact method and decision rule](protocol.md). [Preparation](../../../../../research/prepare_ilm_hands.py) authenticates the private source and normalizes the images. [Emission](../../../../../research/emit_ilm_hands.py) writes all rankings without access to the answer key. [Verification](../../../../../research/compare_ilm_hands.py) binds the five runs. [Scoring](../../../../../research/grade_ilm_hands.py) then joins labels. The [CPU matrix replay](../../../../../research/replay_ilm_hands.py) recomputes dot products in separate arithmetic. The [independent recount](../../../../../research/recount_ilm_hands.py) checks credit and paired uncertainty from the source records. Across 12,811,005,625 dot products, the CPU and GPU selected the same first address for every learned representation and every Qwen representation. The raw pixel control changed one first choice in each bank. Four rankings had a CPU disagreement at the boundary of the top five, three under raw pixels and one under uncentered Qwen. The largest reversal was 3.58 × 10⁻⁷. The [recount](recount.json) preserves the original GPU positions.

Use the [STUST Chinese handwriting dataset](https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist) for noncommercial research under the source terms. Source images, address sequences, embeddings, identities and individual scores remain private.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
