# How much can better stopping recover?

[New comparison](wmt20.json) · [Scoring plan](../news.md) · [Upper bounds](limits.json) · [Recount](../../../../research/tied_writing/ceilings.py)

Tied recovered **69.6%** of the observed difference between Folded and Shared on the screened 2020 news set. The average of the two translation directions was 0.2311 for Tied, 0.1201 for Folded and 0.2795 for Shared. The paired improvement over Folded was 0.1110, with a 95% interval of 0.1038 to 0.1183 from resampling whole documents. The registered test also required at least 90% valid stops in each direction. Only 859 of the 996 answers into English finished in the 192 actions allowed.

| Target | Responses | Tied finished | Tied | Folded | Shared | Tied vs another reference |
|---|---:|---:|---:|---:|---:|---:|
| English | 996 | 859 | 0.3332 | 0.1819 | 0.3757 | 0.1717 |
| Chinese | 802 | 774 | 0.1289 | 0.0583 | 0.1832 | 0.0127 |

The score is mean sentence chrF₂ on a scale from zero to one, with incomplete or invalid answers scored zero. The last column uses another document's reference in the same direction. It measures how much credit can come from similarities to other sentences in the same language. These are project scores on screened inputs. They cannot be compared directly with official WMT system scores or read as the percentage of sentences translated correctly.

### An upper bound without a new model run

Keep each completed answer fixed. Let *m* of *n* answers be eligible for replacement and give each the best possible score of one. If these answers currently score zero, at most *m/n* can be added to the mean in that direction. This bound permits a successful rewrite of the entire answer.

* The Tied and Shared writers both finished on 814 English and 762 Chinese answers. Differences on these cases alone contribute 0.03815 of the 0.04837 overall shortfall.
* All 28 incomplete Chinese answers together can add at most 0.03491 to the mean Chinese score. Even perfect translations in their place would reach only 0.16385, against 0.18318 for Shared.
* In 49 of 137 unfinished English replies and all 28 unfinished Chinese replies the [last block of marks repeats three times](../../../../research/glyph_law/translations.py). The block has 4 to 32 cells. Replacing these replies alone by perfect answers would bring the two-direction score to at most 0.27313.

These are limits on interventions restricted to particular answers. A model that changes the content of already completed replies is outside the bound. The earlier [2019 news](wmt19.json), [original](translations.json), [additional](additional.json) and [OPUS](fresh.json) comparisons are retained separately.

To repeat the calculation with the private archive present, run the following command from the project root.

```sh
python -m research.tied_writing.ceilings 9aeafd49c2b99bd871e055b0277044c0e4d59f7ad8558ce95a821c55d75dece3
```
