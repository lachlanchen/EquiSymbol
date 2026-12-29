# More correct totals, less consistent location of other fields

The adapted reader returned the exact printed total on **109 of 147** held scans from 51 company keys. The [five-field reader](../detector-transfer/) returned 66. Across the same photographs 57 errors became correct and 14 correct totals became wrong. Resampling whole company keys gives a difference of **29.3 percentage points** (95% interval 10.4 to 50.0). Giving each company equal weight moves the two rates from 41.9% to 72.5%. The [source split](protocol.md) uses the training portion of ICDAR 2019 SROIE. Company spellings can vary across branches. Neither the official SROIE test labels nor the four missing role labels on these scans entered the study.

The only second reader that qualifies is an explicit **total-only** option. For general inspection use the [five-field reader](../../../docs/receipts.md). Check the returned line against the original. Neither application checks tax, currency, arithmetic or the identity of a transaction.

## What the reader changed

The [training scans](prepare.json) added 7,815 possible printed amounts from 466 photographs. Of 448 usable total matches, 287 had several possible locations. A shared detector and a pen with four more marks learned the additional print. Three matched selectors then trained on the same order of images. **Set** adds the probabilities assigned to all compatible locations. **First** chooses one. **Empty** also teaches the other four roles as absent in the new collection, which gives the total a smaller share of the loss. The [calculation](derivation.md) shows how a single arbitrary location can reverse a gradient. The trained models do not establish an advantage for summing here.

| SROIE training holdout | Exact /147 | Numeric only /131 | Right line and value /34 | At least one matching proposal /147 | Equal company rate |
|---|---:|---:|---:|---:|---:|
| Outside, previous | 66 | 66 | 6 | 123 | 41.9% |
| First | 104 | 92 | 21 | 126 | 72.0% |
| Empty | 107 | 95 | 24 | 126 | 75.9% |
| Set | 109 | 98 | 27 | 126 | 72.5% |

Only 34 scans had exactly one annotated word equal to the full amount with usable coordinates. A line requires bounding-box intersection over union of at least 0.5. The Set gain over First was 5 totals, with nine gains and four losses (3.4 points, −1.9 to 10.6). On the 131 numeric-only totals, the gain versus Outside was 24.4 points (−6.7 to 50.7). The additional currency marks explain only part of the observed gain in counts. Precision of the estimates depends on the size of each vendor group. The [complete results](result.json) include all changes of direction and the cases when no proposal overlapped.

## The earlier receipts

| CORD v2 | Reader | Correct including absence /500 | Correct absences | Printed exact | Printed exact and located | Five correct /100 | Total correct /100 |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Outside |465|152/160|313/340|311/340|78|95|
| | First |469|155/160|314/340|314/340|78|94|
| | Empty |468|157/160|311/340|310/340|78|96|
| | Set |475|157/160|318/340|318/340|80|96|
| Test | Outside |450|160/174|290/326|290/326|70|89|
| | First |445|157/174|288/326|288/326|64|87|
| | Empty |453|167/174|286/326|286/326|68|88|
| | Set |442|156/174|286/326|285/326|64|88|

The lower limits for the change in exact, located fields between Set and Outside were −0.28 and −3.98 points. The test limit crossed the registered −3 point margin. Set beat Empty on validation by eight located fields but lost one on test. These changes rule out both a five-field replacement and a claim of consistent gains from leaving the four other roles unlabeled.

## Cost and reproduction

The adapted path uses 6,066,409 parameters, up from 6,065,637. The [detector](detector.json), [pen](pen.json) and [Set selector](set.json) took 4,800, 5,200 and 4,000 updates. Their three service clocks sum to 204.2 seconds. The sampled GPU board counter rose by 56.2 kJ across the measured sections. This excludes previous training, preparation, preflight, the two other selectors and evaluation. On the 147 additional scans, [warm inference](emit.json) including image decoding took a median 14.6 ms per image for Set versus 13.8 ms for Outside on one RTX 4090 D. The comparison ends before delivery to a browser.

All four readers returned five decisions per photograph. The [seal](seal.json) checks the 24 transcription paths, field choices and available physical source cuts on 347 photographs before joining labels. The [independent recount](check.json) reproduced all 57 intervals to within $5.6\times10^{-17}$. Each interval uses 10,000 paired draws, with whole receipts as the blocks on CORD. The [implementation](../../../research/receipt_transfer/) and [training rules](learning.md) describe the counts, the CTC alphabet and the selection rule. Fitted additions and individual readings stay local. Original sources include [Park et al., CORD](https://github.com/clovaai/cord) and [Huang et al., ICDAR 2019 SROIE](https://arxiv.org/abs/2103.10213) via the [jsdnrs edition](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), both under CC BY 4.0.
