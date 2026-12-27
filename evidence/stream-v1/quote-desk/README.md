# What the quotation desk returned

Both readers use the same browser page. The four short passages and eight questions were fixed in an earlier interface test. Each has a passage edit and an unrelated question. These checks test the product and its failure modes. They cannot estimate general accuracy.

| Reader | Original questions | Edited passages | Correct refusals | Browser calls |
|---|---:|---:|---:|---:|
| [Always select](whole.json) | 7/8 | 2/4 | 0/4 | 20 |
| [Allow withholding](empty.json) | 7/8 | 3/4 | 4/4 | 20 |

When the weekend closing time changed from four to three, the second reader changed its selected ink from 四点 to 三点. Both readers answered 武汉 for the second collection site. The sample was collected in 昆明 and sent to 武汉. The error persisted when the collection site changed.

[Desktop](whole/original.png) · [Phone width](empty/mobile.png) · [Withheld](empty/missing.png) · [Photos](whole/photo.png)

The remaining calls used token IDs, two photos, two EQG streams and the first quotation as input. Each of the three alternative encodings reproduced the original answer. Reopening the returned marks preserved the source pixels. The linked JSON records bind the model, source images, answers, clocks and [screenshots](empty/). The ZIP files contain the actual browser responses.

The first attempt to wait for a response used a JavaScript expression blocked by the page's content security policy. The test now waits for the submit button to become available. The original policy and questions stayed fixed.

[Use the local reader](../../../docs/quotation-reader.md) · [Checks](../../../research/quote_desk/check.py) · [Decision rules](protocol.md)
