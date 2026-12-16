# Measured inventory before training

The first constructor check rejected the [predicted count](protocol.md). The two distinct decoder layers contain ten 384 by 384 attention maps and six 384 by 512 feed-forward maps, counting transposes. This gives **2,654,208** matrix entries. The protocol overcounted these by 1,536. The normalization count of 7,680 was correct. The architecture, fit and tests remain as registered.

| Part | Learned scalars |
|---|---:|
| Recurrent decoder matrices | 2,654,208 |
| Separate normalization gains for eight uses | 7,680 |
| Six rank-32 page adaptations, including gains | 199,680 |
| Map from page state to the writing interface | 65,536 |
| Other writing parameters | 1,280,742 |
| **Writer** | **4,207,846** |
| Reader, optical projection and spelling | 16,377,335 |
| Joint line camera | 671,813 |
| **Complete system** | **21,256,994** |

The untrained writer and its saved copy each contain 4,207,846 unique parameters. The [five checks](../../../tests/test_folded_writing.py) compare the output and gradient to an explicitly expanded network, check the eight incremental histories, verify the bound used for channel selection, test gradients through the frozen reader and restore a writer from serialized parameters. The tests use disposable weights. The projected full system uses one learned scalar for every 100.09 in the local 2,127,532,032-parameter reference. A trained system must also be counted on restoration. Speed, memory and task performance require separate measurements.
