# What does the language model gain from a photographed page?

The same text can enter the reader in two ways. A full photograph supplies image patches. Our [camera and boundary model](../) instead cuts out and orders individual glyphs and reads them into a provisional transcript. With the transcript supplied on its own, our 79.52M-parameter model answered more questions exactly than the local Qwen3-VL-2B partner. **The partner did best with a two-part prompt.** A [second experiment](alignment/) found similar results after replacing the photograph with white paper. The comparison establishes sensitivity to the transcript and prompt format. It leaves the contribution from the particular photographed shapes uncertain.

## Same questions, same stopping limits

We reused 96 English and 76 Chinese articles from the [visual reading study](../../reading-layer/), with two questions for each article. The rendering, automatic layout and language interface were fixed before seeing replies. The native control uses the same transcript. Qwen3-VL-2B-Instruct was restored locally at revision `89644892e4d85e24eaac8bacfd4f463576704203` with 2,127,532,032 parameters, including 406,957,056 in the visual tower. No weights were fitted here. The published training sets of external models may have contained these texts. We did not test general dialogue in this experiment.

Each cell of the table gives the number of naturally stopped exact answers, followed in parentheses by the number of articles with both answers exact. The clean and damaged versions use the same articles. English has 192 questions and Chinese 152.

| Model and input | Clean English | Damaged English | Clean Chinese | Damaged Chinese |
|---|---:|---:|---:|---:|
| Native, transcript | 89 (19) | 91 (21) | 35 (5) | 34 (5) |
| Partner, transcript | 34 (6) | 35 (6) | 16 (2) | 16 (2) |
| Partner, photograph | 90 (26) | 89 (24) | 22 (5) | 20 (5) |
| Partner, photograph and transcript | 111 (33) | 109 (31) | 43 (10) | 47 (11) |

The [primary test](design.md) asked if supplying our transcript to the partner improved over both the native model on the same transcript and the partner on the image alone. It failed. On damaged pages, partner minus native from transcripts was −29.17 percentage points in English (paired 95% interval −36.98 to −21.35) and −11.84 in Chinese (−19.08 to −4.61). Relative to the photograph alone the corresponding differences were −28.12 and −2.63 points.

Adding the transcript to the photograph gave gains over the photograph of 10.42 points in English (4.17 to 16.67) and 17.76 points in Chinese (9.87 to 25.66). Against the transcript alone, the gains were 38.54 and 20.39 points. These secondary comparisons change which types of inputs the model receives. The [position-matched image controls](alignment/) keep the visual input positions occupied and test which content matters.

## Translation changes with the collection

We measured character n-gram F-score (chrF2, unit scale) for 128 examples in each output language, 64 each from OPUS and FLORES. Both systems received the same readings of individually presented character images. Aggregate gains of 0.0340 in English (95% interval 0.0095 to 0.0575) and 0.0296 in Chinese (0.0042 to 0.0561) concealed a reversal. The partner improved on FLORES and lost on OPUS in both languages.

| Target | Model | OPUS | FLORES | Combined |
|---|---|---:|---:|---:|
| English | Native | 0.5805 | 0.5152 | 0.5479 |
| English | Partner | 0.5534 | 0.6103 | 0.5819 |
| Chinese | Native | 0.3070 | 0.1989 | 0.2529 |
| Chinese | Partner | 0.2724 | 0.2926 | 0.2825 |

## Physical output and cost

The partner's trained lexical table supplies a probability distribution. At each step the [visible decoder](../../../../radial/stream_page_language.py) chooses successive glyph edges, emits a delimited image sequence and reads that sequence back into the address used by the next step. The path algorithm keeps all tied maximum continuations and follows the first surviving edge in the same order as the complete menu. The [Lean proof](../../../../research/formal/StreamPeak.lean) concerns that path decision. It makes no claim about summed branch probabilities or semantic quality. The same selection can be implemented using ordinary lexical scores. The partner retains its full pretrained parameter table.

There were 5,496 logical requests and 3,786 unique executions after exact input sharing. We allowed 48 steps per answer and 192 per translation, including stop. Each run used the same frozen settings and the local image stream. One RTX 4090 D took 1,871.5 s with 4.39 GB peak allocated device memory. The board counter increased by 0.06877 kWh, which includes other board consumption and excludes the host. We verified all 70,820 action records, and a [second pass](replay.json) reproduced the strokes, feedback addresses, text and stopping outcome of all 27 distinct first requests across 34 categories, 739 steps.

[Input census](inputs.json) · [Emission ledger](freeze.json) · [Scores and paired intervals](result.json) · [Recount](verification.json) · [Follow-up](alignment/) · [Local entry point](../../../../radial/answer_page.py)
