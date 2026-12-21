# Which of two equal amounts is the total?

[Original photograph](https://commons.wikimedia.org/wiki/File%3AReceipt_from_Lawson_in_South_Tangerang%2C_Indonesia_with_QRIS_CPM_%282025-09-02%29.jpg) · [Original file](https://upload.wikimedia.org/wikipedia/commons/1/17/Receipt_from_Lawson_in_South_Tangerang%2C_Indonesia_with_QRIS_CPM_%282025-09-02%29.jpg) · © VulcanSphere / Wikimedia Commons / [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

This is a public demonstration outside [the comparison on CORD](protocol.md). The 2025 photograph from South Tangerang has a discount, two occurrences of 13,000 and a printed zero. We selected it for its language, layout, date and licence. We inspected it to set the checks below, before running the new training or trying any reader on this picture. It is one example. It cannot estimate error rates in a new population.

Read the original 1,274 by 1,522 photograph as a whole. SHA-256 `9bf5e29254a26e7d838831cf220cbc49875b4806ad32005bb5932a6dbe7072b2`. Use the published CPU command on one core with the earlier [Joint model](../amount-reader/), the two matched fits and the two crossed conditions. Preserve all five outputs, including omissions and incorrect amounts. Record whether each predicted value agrees with the visible line, and whether the **centre of the returned crop** falls on that amount. A centre check is a weak indication of which occurrence was selected. Inspect the actual pixels as well.

| Field | Literal reading | Centre window in original pixels, left, top, right, bottom |
| --- | --- | --- |
| Tax, PPN | 1,387 | 978, 851, 1,102, 910 |
| Total, Total Belanja | 13,000 | 937, 687, 1,082, 741 |
| Cash | Absent | The payment line below the total is electronic |
| Change, Kembalian | 0 | 1,060, 796, 1,095, 843 |
| Subtotal | No decision | The pre-discount amount and tax base have distinct labels |

Report separately if a total selects the payment line below, with centre in (945, 742, 1,088, 795). Bounds are half open. No arithmetic repair or recognition of the field names by a separate system. Read the emitted anonymous glyphs and check any witness packet against the source pixels. The original file and unabridged outputs stay local. Only output strips within the price section (160, 452, 1,160, 932), and absence decisions, are reproduced here. The strips are crops under the original licence. Preserve addresses of other outcomes by hash and status. No receipt details from the private comparison are included.
