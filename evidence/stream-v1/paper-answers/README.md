# Answers and citations from complete papers

When the first region missed the cited text and a later region found it, the five-region reader improved the answer on 21 of 44 questions and worsened it on one. When the first region already found the evidence, the direction reversed, with two gains and nine losses among 24 questions. The rank of the cited passage was available only in the evaluation. It cannot be used to make the choice at the desk.

On the main panel, five regions increased word F1 by **11.27 points** over one region, with a 95% interval of 4.88 to 17.61 points. The number of exact answers linked to partially aligned evidence went from seven to twelve. The lower limit on that increase reached zero. The five-region option remains experimental for full PDFs.

## What the application received

The [optical reading study](../printed-lines/) supplied 88 real PDFs and 297 questions from [QASPER](https://aclanthology.org/2021.naacl-main.365/). All had been studied. We reconstructed the selected regions from the original page images and checked their geometry, digests and glyphs. Lines proposed the text and Match ordered the regions. No searchable PDF text was required. The native answer is the first region's reader output.

A separate, local Qwen3-VL-8B writer read up to five regions (Several), the first one (One), pictures of up to five with a pictured question (Images), or the selection for a question on a different paper (Other). When all the necessary symbols could be projected, Several, One and Other used that projection. Otherwise the writer used the pictures. The writer always received the original question. Every position was retained, including capped answers.

## Main panel of 44 papers

|Method|F1 out of 100|Exact / 149|Exact with partial evidence|Exact with strict evidence|Caps|Writer seconds|
|---|---:|---:|---:|---:|---:|---:|
|Native|13.10|11|2|0|—|—|
|Several|30.41|24|12|2|4|130.90|
|One|19.15|17|7|0|1|71.16|
|Images|30.44|24|11|1|4|155.69|
|Other|11.41|16|0|0|0|99.91|

A supported exact answer requires both a matching reference answer and an aligned region for that same answer. Its denominator is the whole panel. A single regional match cannot establish every claim in a long answer. Changing the paper prevented evidence credit by design. The 16 exact answers on Other show why answer matching alone is insufficient. The difference in F1 against Other was 19.00 points [12.76, 25.18], and the supported exact difference was 8.05 points [4.05, 12.67].

Several gained six supported answers and lost one against One, a 3.36-point difference [0.00, 7.30]. All six gains occurred when a later region found cited evidence. In 81 questions none of the top five regions matched. Several still won 22 and lost six by word F1 on those questions, with no supported credit. Against Images the overall F1 difference was −0.03 points [−1.91, 1.42]. Each interval uses 10,000 paired resamples of complete papers. These intervals are unadjusted.

|Question type|Questions|F1 gains / losses against One|Supported gains / losses|
|---|---:|---:|---:|
|Binary|16|5 / 1|3 / 0|
|Extract|71|22 / 8|2 / 0|
|Free response|18|4 / 2|0 / 0|
|Missing answer|5|0 / 0|0 / 0|
|Multiple annotation types|39|14 / 5|1 / 1|

Several used a symbol projection 38 times (11 F1 gains, three losses, two supported gains) and pictures 111 times (34 F1 gains, 13 losses, four supported gains, one loss). As region availability determined the route, these strata cannot identify which representation is better.

## Earlier panel of 44 papers

|Method|F1 out of 100|Exact / 148|Exact with partial evidence|Exact with strict evidence|Caps|Writer seconds|
|---|---:|---:|---:|---:|---:|---:|
|Native|16.12|17|5|0|—|—|
|Several|30.17|28|5|2|1|136.50|
|One|26.67|29|3|0|0|73.95|
|Images|28.31|26|5|2|2|152.14|
|Other|17.69|25|0|0|0|102.06|

On this panel the F1 difference against One was 3.50 points [−2.77, 9.26]. The corresponding supported difference was 1.35 [−1.94, 4.46]. The earlier panel gives weaker evidence for an extra region.

## Cost and verification

Rebuilding the inputs took 87.89 seconds. The writer pass on one RTX 4090 D took 989.93 seconds, including 63.36 seconds for restoration. The full board consumed 244.33 kJ across this interleaved run. Peak GPU allocation was 17.65 GiB. The tables count additional answer calls only. Prior optical indexing, training and verification are separate. The physical replay took 156.17 seconds. The shell and the reader initially requested the same GPU reservation. The first process exited before producing any answer. The successful owner used the reader's own lock.

An independent implementation checked all 11,880 scores and 64 interval comparisons. The maximum difference was below 0.000000000000001. The experiment tests short answers with a local pretrained companion. Pretraining exposure to the papers is unknown. Individual questions, writer responses and source scans stay private.

[Plan](protocol.md) · [Input reconstruction](sources.json) · [Writer](read.json) · [Image replay](seal.json) · [Results](result.json) · [Recount](check.json) · [Paired changes](paired.json) · [Code](../../../research/paper_answers/)
