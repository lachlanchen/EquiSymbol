# Sharing parameters among rare pictures

On 10,592 hidden positions the frequency allocation reproduced 6,448 original pictures, compared with 6,420 for a dense output layer more than eleven times its size. We kept the dense layer as the established option. Only **219** positions fell outside the 2,048 most frequent pictures. The [design](design.md) required 1,024 to evaluate the cost of sharing parameters for the rest of the alphabet.

Each of 662 paragraphs contributed 16 hidden positions. The first 259 came from the unused portion of the earlier overlap screen. Another 161 English and 242 Chinese contexts came from MLQA. They have been used to test question answering, but these positions had never been scored for restoration. The 47-character overlap screen reduces the risk of copying a training passage. Short phrases and shared subject matter remain possible. The same positions were scored separately with the ink visible.

| Hidden positions | Count | Dense | Original shared | Compiled shared | Random | Frequency |
|---|---:|---:|---:|---:|---:|---:|
| All | 10,592 | 6,420 | 6,365 | 6,370 | 6,371 | 6,448 |
| Ideographs | 3,948 | 1,170 | 1,116 | 1,118 | 1,119 | 1,191 |
| Outside the frequent set | 219 | 0 | 3 | 4 | 5 | 11 |
| Ideographs outside it | 203 | 0 | 2 | 3 | 4 | 10 |

The frequency allocation gained 89 answers and lost 61 against dense. The difference was 0.264 percentage points (paired 95% interval 0.038 to 0.491). On ideographs alone it gained 65 and lost 44, a difference of 0.532 points (0.025 to 1.043). Its ideograph advantage over random allocation was 1.824 points (1.111 to 2.560). The intervals use 10,000 paired draws of paragraphs within collection. The small outside subset included only 11 correct predictions even for the best method.

The unprocessed drawings never matched the exact byte image of an obscured character. The fixed interpreter still read 6,254 correctly. After frequency allocation it read 6,448 correctly, with 293 gains and 99 losses. With the original ink **visible**, copying the source is exact by definition. Repainting and then applying the dense layer recovered 10,459, while the frequency model recovered 10,521. Replacement would damage 71 visible characters even under the latter model. We preserve visible pixels.

## First change in each direction

The table gives zero-based passage and hole indices in the output archive. Each cell shows the actual 16 × 16 image.

| Frequency versus dense | Passage | Hole | Unprocessed | Dense | Frequency |
|---|---:|---:|---|---|---|
| gain | 133 | 12 | ![](pictures/bc9b9d22fcc5c281d9715168e52cadb798d29f27e089a5cb96a2bd37b4dad439.png) | ![](pictures/ff68049bfcdd18f6dc03ad62f6ed0e134920ee9f8d06eb0fc703c28571b30f40.png) | ![](pictures/e24875a3b5095e558580c4314fe5fe267d4f52ced0eb151509f67d8e3064f6a3.png) |
| loss | 128 | 14 | ![](pictures/2543f1608d1986b838fdda0daad67de4ab9908eb1ff747df56f617378a86e948.png) | ![](pictures/2a8ce9fa7a14262360a2a22e111794b7fb17eeb2bb0dc93670db0aea0453e5dc.png) | ![](pictures/f20b474bc5f86ac3e9a21051405064cf7622a6629ec08203567792a5f4adfd16.png) |

## Collection counts

The unprocessed column counts legible names. All other result columns count exact image matches. The [audit](result.json) recomputed all 48,348 scores at each of 21,184 sites per trained head. No maximum was tied. The largest absolute discrepancy in a log probability was below 0.000002.

| Collection | Hidden | Unprocessed names | Dense | Original shared | Compiled shared | Random | Frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| cosmopedia | 368 | 306 | 306 | 306 | 306 | 305 | 308 |
| finemath | 496 | 425 | 421 | 425 | 425 | 424 | 423 |
| fineweb | 896 | 716 | 713 | 714 | 713 | 715 | 715 |
| library | 448 | 288 | 285 | 284 | 284 | 283 | 286 |
| mlqa-en | 2576 | 2115 | 2114 | 2114 | 2116 | 2112 | 2117 |
| mlqa-zh | 3872 | 1145 | 1294 | 1246 | 1249 | 1257 | 1310 |
| more-wiki | 384 | 314 | 312 | 313 | 313 | 312 | 311 |
| stories | 32 | 31 | 31 | 32 | 32 | 31 | 31 |
| textbooks | 224 | 203 | 205 | 204 | 204 | 206 | 205 |
| wikipedia-en | 592 | 465 | 469 | 467 | 468 | 467 | 468 |
| wikipedia-zh | 704 | 246 | 270 | 260 | 260 | 259 | 274 |

## Same observations, different parameter sharing

The camera predicts a 16 × 16 drawing. The next model sees that drawing alone, without the question, the source, the name of the hidden sign or the writer's hidden state. It selects one of 48,348 distinct training images. A code made from four coordinates in a field of size 223 lets all images share 892 class rows. A direct row replaces the shared score for a single image. The model applies one softmax over all images after replacement. The [rank and information calculations](allocation.md) show what this choice allows when the input is held fixed.

The training set contains 43,878,584 supervised positions. The 2,048 most frequent pictures occupy 98.68% of these positions. We gave those pictures individual parameters and compared against an equal number of randomly selected addresses. A third run used the same compiled training path with no overrides. All three use the identical observations, order, seed and 16,384 updates. None of them alters the pretrained visual writer.

| Learned readout | Trained weights including feature layers | New training time | Median time to select 2,048 pictures |
|---|---:|---:|---:|
| Dense, retained | 12,820,700 | — | 3.26 ms |
| Original shared, retained | 624,508 | — | 5.54 ms |
| Shared, compiled for training | 624,508 | 180.67 s | 5.72 ms |
| Random rows | 1,150,844 | 185.14 s | 6.97 ms |
| Frequent rows | 1,150,844 | 184.40 s | 6.96 ms |

Times for the ten passes use one RTX 4090 D in batches of 128. Each new fit used about 2.01 GiB of peak allocated GPU memory and approximately 0.014 kWh measured across the board. The allocated models each store 4,620,792 bytes. The reduction in learned weights is 11.14-fold within this stage. Adding the 38,782,421-parameter painter and 908,352-parameter optical network changes 52,511,473 to 40,841,617 parameters (22.2% fewer). Both use the same image bank. Training still constructs a transient matrix of 48,348 × 257 values. In this initial implementation the smaller GPU layer took longer to select images. An [exact search for the highest scoring image](search/) subsequently reduced that time on the same weights. It beat the dense control for both CPU batch sizes. The dense control still won on the GPU.

[Eligibility and selected addresses](sources.json) · [Shared fit](shared.json) · [Random allocation](random.json) · [Frequency allocation](frequent.json) · [Outputs before grading](freeze.json) · [Paragraph counts](paragraphs.jsonl.gz) · [All paired comparisons](result.json)
