# Writing a short answer from visual marks

A language writer adapted to 6,395 English training questions gave **424 exact answers in 919 test questions** on [FairytaleQA](../continuing-ink/). Our compact reader gave 310. Supplying the adapted writer with an unrelated page reduced its exact count to 29. The adaptation improved answer quality. The extra visual prediction at each writing step did not establish a benefit.

The test repeats stories evaluated in an earlier experiment. Pretraining exposure is unknown. This qualifies one method for a [separate application test](../parallel-stories/protocol.md). It cannot establish general reading ability or justify replacing the quotation reader.

## Visible input and output

Both the story and the question arrived as pictures. Lines and Root supplied ordered visual marks. The original marks, locations and proposed readings were retained separately. The language model received only the available spelling of that reading, with unrecognized marks represented by a placeholder. The raw story transcript was supplied only for the typed control.

We used the language part of [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). We removed its image branch. Each language action writes a short strip from our original 704-mark alphabet or stops. We projected the output stream to text only after producing these marks. Its alphabet constrains what the writer can draw. It cannot return arbitrary unknown shapes from the original alongside its generated words.

## How much should a visual forecast change a language prediction?

We grouped 102,305 permitted actions by their visible onsets, accounting for a leading space. The compact Continue writer forecast the mark. The larger writer decided among strips within a group. The [probability law and Lean proofs](law.md) give the minimum relative-entropy change for the requested onset masses. A mixture of two whole-answer laws pays at most one extra bit compared with either law on the same stopped sequence. Greedy decoding has no such quality guarantee. We evaluated both the pure redistribution and that mixture.

## All questions

The denominators are 920 validation and 919 test questions, with 23 stories per split. F1 measures normalized word overlap on a scale of 0 to 100. Exact allows the same normalization. Verbatim requires the literal answer string. Complete requires a readable nonempty answer and a natural stop. Unavailable, empty or capped replies receive zero.

|Reader and view|Val F1|Exact|Verbatim|Complete|Test F1|Exact|Verbatim|Complete|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Root|51.19|274|120|920|53.88|310|155|918|
|Continue|49.76|261|200|887|53.24|292|219|882|
|Pretrained language|56.50|208|144|882|59.74|226|155|891|
|Adapted language|68.31|414|362|916|69.58|424|351|911|
|Visual redistribution|53.76|285|219|889|56.56|324|248|881|
|Whole-answer mixture|66.90|408|355|905|68.86|424|355|901|
|Mixture on typed input|66.77|407|355|905|68.85|424|357|901|
|Mixture on another page|13.49|33|30|916|12.66|28|25|914|
|Adapted on another page|14.71|37|34|920|13.80|29|26|919|

The mixture changed 253 validation and 238 test answers relative to the adapted writer, counting the sequence of marks and the stopping condition. It gained 103 and lost 96 test questions by F1. The lower limits against the adapted control missed the prescribed −1-point margin in both splits. We selected the adapted writer under the [registered criteria](protocol.md).

|Difference on the same question|Validation|Test|
|---|---:|---:|
|Adapted language minus Root|17.11 [13.50, 20.58]|15.70 [13.28, 18.07]|
|Adapted language minus Continue|18.54 [15.44, 21.27]|16.35 [13.67, 19.23]|
|Adapted language minus Pretrained language|11.80 [9.86, 13.63]|9.84 [7.42, 12.22]|
|Adapted language minus Adapted on another page|53.60 [49.65, 57.88]|55.79 [52.14, 59.22]|
|Whole-answer mixture minus Adapted language|−1.40 [−2.69, 0.03]|−0.73 [−2.01, 0.54]|
|Visual redistribution minus Adapted language|−14.55 [−17.09, −11.65]|−13.03 [−15.51, −10.27]|
|Whole-answer mixture minus Mixture on typed input|0.13 [−0.42, 0.55]|0.01 [−0.22, 0.30]|

Intervals use the same 10,000 paired draws of complete stories within a split. They quantify variation between stories at one fitted state. The comparison to pretrained language uses the same restricted visual alphabet, prompt and reader.

## When copying one stretch of the page is insufficient

Every reference in this subset contains at least three normalized words. None is a contiguous sequence in the story, the question or any answer in the original compact writer's two training sets. The validation and test denominators are 180 and 184 respectively.

|Reader and view|Val F1|Exact|Verbatim|Complete|Test F1|Exact|Verbatim|Complete|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Root|30.39|0|0|180|27.73|0|0|184|
|Continue|31.65|1|1|173|31.14|2|1|170|
|Pretrained language|40.57|2|1|172|43.74|4|0|176|
|Adapted language|48.07|18|15|180|48.18|16|7|179|
|Visual redistribution|36.19|4|3|176|32.03|3|1|168|
|Whole-answer mixture|47.57|18|12|178|47.48|12|5|175|

Only seven answers by the adapted model matched the literal wording on the harder test subset. The gap between word overlap and complete wording matters in applications that require an explanation.

Removing previously inspected optical questions left 874 validation and 873 test questions. The adapted writer gave 393 and 402 normalized exact replies, with F1 of 68.32 and 69.33 respectively. These are subsets of the same comparison.

## Computation and checks

The [adaptation](train.json) changed 6,225,920 parameters over 1,006 updates in 200.40 seconds on one RTX 4090 D. It used 60.18 kJ of board energy. The two passes contained 12,790 visits and 121,138 supervised strip decisions. The adapter is 24,911,960 bytes. The [full comparison](read.json) retained 1,720,574,976 language parameters and 38,800,094 compact reader and writer parameters as well as the updates, totalling 1,765,600,990. Peak allocated memory was 7.33 GiB in training and 4.86 GiB during the comparison. This is a larger model than the compact reader.

The complete comparative pass took 993.43 seconds plus 7.83 seconds to restore. It used 170.81 kJ measured at the board, excluding host power. This includes three input views, seven response conditions and archive construction. These are shared batch costs. They cannot predict latency for a single user.

We recovered the same compact answers on 5,517 page and question presentations. The [physical check](seal.json) verified every reply against its sequence of strip actions and every terminal decision. The largest accumulated mixture log error was below $3 \times 10^{-14}$. A [second computation](check.json) reconstructed the scores of 12,873 answers and all 140 paired intervals. The original setup rejected a nonunique upstream identifier before fitting. We kept every distinct training example and checked its position on the original roster.

[Schedule](schedule.md) · [Training roster checks](course.json) · [Disposable update](preflight.json) · [Scores and decision](result.json) · [Experiment code](../../../research/first_mark/) · [Visual and language decoder](../../../equisymbol/strip_author.py)
