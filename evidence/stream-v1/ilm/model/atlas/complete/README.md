# All 6,882 questions reach the atlas in its own print

The picture converter lost 175 questions in the [first comparison](../). All 175 contained one mark drawn as a boxed code, covering 12 different pictures. The [extended index](../../../../../../radial/offline/atlas_index.js) recognizes those marks by their actual appearance. The atlas now receives exactly the same cells as it does from its own keyboard. On these questions the repair recovered **169 complete replies** without losing a previous success.

## Where the replies changed

| Request | Cases | Original converter | Extended | Atlas keyboard | Entry changed | Rejected |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main, Heading | 256 | 249 | 254 | 254 | 5 | 0 |
| Main, English | 1,280 | 1,217 | 1,241 | 1,241 | 25 | 0 |
| Main, Chinese | 1,280 | 1,147 | 1,170 | 1,170 | 24 | 34 |
| Absent entry, Heading | 96 | 0 | 0 | 0 | 0 | 96 |
| Absent entry, English | 480 | 0 | 0 | 0 | 0 | 480 |
| Absent entry, Chinese | 480 | 0 | 0 | 0 | 0 | 466 |
| Changed subject, English | 1,280 | 1,217 | 1,242 | 1,242 | 25 | 0 |
| Alternative form, English | 225 | 183 | 218 | 218 | 35 | 0 |
| Changed subject, Chinese | 1,280 | 1,141 | 1,166 | 1,166 | 25 | 32 |
| Alternative form, Chinese | 225 | 174 | 206 | 206 | 34 | 3 |
| **All** | **6,882** | **5,328** | **5,497** | **5,497** | **173** | **1,111** |

The two applications now agree on all 264,852 input cells. The conversion replaced 228,039 and retained 36,813 byte for byte. For every question we also compared the delivered pictures and provenance, the stop and the address scores against the original atlas run. All matched. [Check the frozen responses](freeze.json) and [comparison](result.json).

A correct illustrated answer requires the right subject, entry and sequence of available pictures. On absent entries we count rejections separately. Of 1,056 such requests, 1,042 produced no entry and 14 still selected a wrong one. The conversion fixes the typography. The catalogue and its subject and ordering errors remain. These are reused prompts. The [separate writing test](../protocol.md) keeps the first converter. Its 32 enrolled pages are identical under both conversions.

## Match full pictures, including fallback drawings

For each of 28,599 characters the atlas can print, we collect the small writer's normal or fallback drawing, and associate its pixels with the atlas picture. This adds 567 shapes to the 28,535 ordinary source shapes. There are 503 ordinary shapes with no destination. They pass unchanged. No source required a choice between conflicting pictures. The 28,599 entries have only 28,555 distinct destination shapes, so converting back need not recover the original input.

The index selects candidates. After 5,572 insertions into occupied buckets, equality still depends on every pixel. The [inventory check](inventory.json) compares against a separate enumeration and retests all 29,102 sources after a one-pixel change. The runtime accepts only dimensions and RGBA. It preserves unknown shapes. A drawing that exactly coincides with a known glyph remains visually indistinguishable from it.

| Median of five alternating trials, one CPU core | Original | Extended |
| :--- | ---: | ---: |
| Build the index | 1210.8 ms | 102.2 ms |
| Convert all 28,032 common marks | 637.2 ms | 308.2 ms |

On the common marks, construction was 11.8 times as fast and conversion 2.07 times as fast. Converting all 28,599 marks took 303.4 ms. These Node.js v18.19.1 measurements exclude drawing the input, running the models and painting a reply. The code grew from 5,433 to 7,110 bytes. The index uses 494,960 bytes of buffers in addition to 7,450,112 source and 29,285,376 destination bytes. The three checks took 18.0, 32.9 and 2.6 seconds and peaked at 1,618,907,136 group bytes with zero swap.

The [acceptance rule](protocol.md) passed. New combined viewers can use the index while retaining the original question for the writer and for editing.
