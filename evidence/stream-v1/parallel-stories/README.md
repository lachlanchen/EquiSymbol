# The same question about two versions of a film

On 106 paired [DuoRC](https://aclanthology.org/P18-1156/) questions about 55 films, the [adapted writer](../first-mark/) gave exact answers to **33 questions in both versions**. The compact Root reader did so for 30 and the character writer Continue for 21. The adapter helped on retellings. Its small advantage over Root on the original accounts was uncertain. The application missed the paired criterion. The [story reader](../../../docs/story-reader.md) remains experimental.

## Original predictions

Each row includes all 106 requests. F1 is mean word overlap on a 0–100 scale, maximized over that version’s aliases. Exact uses normalized words. Verbatim requires an exact character match. Complete requires a nonempty answer and its normal end signal. Missing pages and incomplete outputs earn zero. The wrong-film control uses the second account’s references.

|Rendering|Writer|F1|Exact|Verbatim|Complete|
|:--|:--|--:|--:|--:|--:|
|Original|Adapted|73.84|64|43|104|
|Original|Root|73.15|64|48|102|
|Original|Continue|66.26|53|37|99|
|Retelling|Adapted|55.75|43|28|106|
|Retelling|Root|46.90|36|28|104|
|Retelling|Continue|40.76|27|18|101|
|Other film|Adapted|2.60|1|0|106|
|Other film|Root|0.31|0|0|106|
|Other film|Continue|1.47|0|0|103|

Only 42 questions shared even one normalized answer across accounts. Each answer was scored against its own account. Reading one version correctly does not guarantee that repeating the answer would resolve the other.

|Difference in mean word F1|Points|95% interval|Gains in exact answers|Losses|
|:--|--:|--:|--:|--:|
|Original, adapted minus Root|0.70|−5.52 to 6.98|10|10|
|Original, adapted minus Continue|7.58|0.58 to 14.94|20|9|
|Retelling, adapted minus Root|8.86|2.16 to 15.64|13|6|
|Retelling, adapted minus Continue|15.00|7.09 to 23.08|21|5|
|Retelling, adapted minus wrong film|53.15|44.18 to 62.10|43|1|

The paired intervals use 10,000 whole-film bootstrap draws with no multiplicity correction. Replacing the story while leaving the question in view reduced the adapted writer to one exact answer. All three systems shared the same visual front end. This comparison cannot isolate pretraining, adaptation or the value of the visual path. The pretrained language weights may have seen these films. The [enrollment screen](enrollment.md) selects short English accounts and questions marked answerable in both accounts. It excludes most of the 160 shared film identifiers.

## Application check

One plot image failed to render and cost two original requests. The other 316 ran individually on one RTX 4090 D with both controls. These calls took 212.08 seconds in total, with a median of 0.677 seconds per request, after 10.65 seconds to load. The measured whole-board change was 23.74 kJ. There were six additional input checks on two training examples using text, glyph packets and token identifiers. The [pixel check](seal.json) reconstructed the saved displays using 1,445 distinct packets. The first verifier sorted the two controls differently after serialization. Restoring the producer’s display order reproduced the original HTML digests without running inference again.

A [fresh command](delivery.json) from outside the checkout reproduced the first nonempty answer, packet bytes, summary and offline page in 14.36 seconds. Chromium opened the page at desktop and phone widths. Exact trace replication **failed**. The [field comparison](trace.json) found 12 differences in control scores, with a maximum absolute difference of 1.20 × 10⁻⁷ or less. The input marks, writer decisions and output marks were unchanged. This replay checks one saved request. It gives no guarantee of identical scores on another device.

[Protocol](protocol.md) · [Inputs](reserve.json) · [Execution](read.json) · [Scores](result.json) · [Recount](check.json) · [Code](../../../research/parallel_stories/)
