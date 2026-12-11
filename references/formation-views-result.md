# Reading the formation of a character from a pictured entry

On 44 held heads the adapted reader recovered the edition's component roles or depiction together with every listed historical category on 29 pages. The preceding bilingual reader did so on 11, and the general reader on two. The model reads a pictured edition that explicitly gives the wording and labels its catalogue examples. Dating an unlabelled inscription and resolving competing etymologies require other evidence. [Full scored answers](../evidence/multimodal/historical-glyph/formation-views/results.json)

| Free answer on the complete page | General reader | Earlier bilingual reader | Repeated full page | Two views |
|---|---:|---:|---:|---:|
| Direction of both roles or edition's depiction | 22 | 15 | 28 | 29 |
| All catalogue categories | 3 | 23 | 44 | 44 |
| Both fields | 2 | 11 | 28 | 29 |
| Natural stop within 96 tokens | 22 | 26 | 44 | 44 |

The comparison used the same 96-token limit for every arm on the primary question. Even if every truncated and currently unsuccessful answer became correct with a longer budget, the general reader could reach at most 24 joint hits and the earlier bilingual reader at most 27. The score gives credit for explicit role direction or a recognized edition phrase and for the listed category names. It can miss good paraphrases and does not grade every other assertion in the reply. [Generated outputs and scoring code](../research/score_formation_views.py) · [Equal-update control](../evidence/multimodal/historical-glyph/formation-views/view-control.json)

Among 32 phonetic compounds the two-view model recovered both components and the script categories on 22. Among the ten remaining compounds, six answers missed only the phonetic component, one missed only the semantic component and three missed both. It recovered the registered depiction phrase and categories on seven of 12 pictorial entries. The first successful held case in source order was 脾. The model gave 肉 for meaning and 卑 for sound. On the first case, 蝡, it retained 虫 for meaning but wrote 奐 for the sound component, where the edition has 耎. Removing the written fields elicited an insufficiency statement on all 44 pages. Substituting another whole page yielded zero joint hits against the recipient. Each condition retained real specimens, and both the heading and the pictured catalogue labels moved with the page exchange. [Source and answer audit](../evidence/multimodal/historical-glyph/formation-views/source-audit.json) · [Authentic model answers](../evidence/multimodal/historical-glyph/formation-views/candidate.json)

The 44 folded head families, their 88 test PNGs and their complete formation targets are disjoint from this round's training examples. Twenty-two heads had featured on earlier Kyoto training rosters. The adapted reader scored 16/22 there and 13/22 on the others. Upstream foundation-model exposure is unknown. On the 24 earlier bilingual pages it retained nine joint answers and recognized an English gloss on 23, compared with nine and 22 before this fit. On the separately phrased 12-page panel the same pages dropped from nine joint hits to three. One answer reversed the roles and one reached the generation limit. [Strata and alternate questions](../evidence/multimodal/historical-glyph/formation-views/breakdown.json)

Both new adapters started from the same weights, received 3,774 examples and 107,344 supervised tokens in the same order, and took 944 optimizer steps. With the second rendering replaced by the original full page, 28/44 were correct compared with 29/44 using both views. The paired difference was one gain, zero losses, with a 95% head-bootstrap interval from zero to 6.8 percentage points. These results support the combined book and task adaptation. They leave the individual contribution of the second view uncertain. [Registered control](../research/formation-view-control.md) · [Books and research sources](paired-views-sources.md)

The two-view fit took 205.7 seconds on two RTX 4090 D cards. Peak allocated tensors occupied 7.67 and 7.87 GiB. The two board counters recorded 0.0246 kWh together, including concurrent services on the second card. The full model has 2,128,420,529 parameters, of which 888,497 were updated. One card can serve the resulting adapter with the existing backbone and alphabet. Two cards synchronized each update in this trial. [Fit receipt](../evidence/multimodal/historical-glyph/formation-views/fit.json) · [Control receipt](../evidence/multimodal/historical-glyph/formation-views/repeat-fit.json)

## Natural questions on new heads

Replacing 2,543 formation questions with 12 conversational phrasings while retaining the original images, targets and rehearsal improved joint answers from 7/24 to 16/24 on fresh heads. The four evaluation phrasings were held out. Eleven families gained and two lost joint credit, a net 37.5 percentage points with a 95% paired family-bootstrap interval of 12.5 to 62.5. All 24 heads were phonetic compounds. The previous trial had exhausted the eligible depictions. The eight heads on earlier Kyoto training rosters went from zero to four joint hits. The other 16 went from seven to 12. This single-seed comparison measures question diversity together with 944 additional updates. [Registration](../research/formation-prompt-transfer.md) · [All fresh answers and grades](../evidence/multimodal/historical-glyph/natural-formation/results.json)

| Natural question, same 24 complete pages | Previous adapter | Continuation |
|---|---:|---:|
| Both component roles | 9 | 17 |
| All pictured script categories | 14 | 22 |
| Both fields | 7 | 16 |
| Both fields scored against the original head after exchanging pages | 0 | 0 |
| Explicit insufficient-evidence answer on stripped pages | 0 | 19 |

The continuation retained 29/44 joint answers on the earlier canonical question. On 24 bilingual requests English gloss hits went from 23 to 21 and joint Chinese/English hits from nine to ten. The deployed formation mode therefore uses this continuation. It reads the pictured evidence and the user's question with no additional annotations when the optional component box is clear. The earlier general and bilingual modes remain available for their respective tasks. [Model weights](../models/vision-chat/controls/natural-formation.safetensors) · [Measured training cost](../evidence/multimodal/historical-glyph/natural-formation/fit.json)

For 遞 the source states 更易也。从辵虒聲。 The natural-question model answered “「辵」表义，「虒」表音。图中收录：篆书。” The previous model selected 鹿 as the phonetic component and added two categories absent from the page. Eight fresh heads still missed at least one field with the continuation, and five stripped pages did not receive credit for explicit uncertainty. [Unedited model output](../evidence/multimodal/historical-glyph/natural-formation/natural.json)

The live desk reproduced the first complete success and first failure in reservation order, with graph annotations disabled. Each submitted page hash, returned token sequence and stop matched the frozen evaluation. The displayed ink PNG was byte-identical to the live model response. Some predicted cells for the rare components in 遞 are blurred even where the decoded text is correct. For 墣 the model emitted 厶 for sound, while the cited entry has 菐. [Success screenshot](../evidence/multimodal/historical-glyph/natural-formation/hit-desk.png) · [Failure screenshot](../evidence/multimodal/historical-glyph/natural-formation/miss-desk.png)
