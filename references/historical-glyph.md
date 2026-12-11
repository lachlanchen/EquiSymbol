# Predicting historical character shapes from modern ink

Type one character or upload a cropped image of a modern glyph. The browser runs a 3,513,480-byte neural checkpoint locally and draws six 32 × 32 predictions. Under each prediction the desk displays an independently selected EVOBC specimen when the catalogue contains one. The user can download a page with the source specimens and dictionary excerpts. A separate vision–language decoder reads that page for open-ended questions. [Open the desk](https://lachlan.lazying.art/EquiSymbol/glyphs/) · [Use your own GPU in Colab](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Vision_Chat.ipynb) · [Sources and licences](https://lachlan.lazying.art/EquiSymbol/glyphs/sources.html)

## What the glyph decoder learns

The only model inputs are a 32 × 32 modern ink image and one of six catalogue categories. For a typed character the desk paints a modern glyph. For an uploaded image it crops the ink and rescales it. The network receives no character ID, reference specimen or dictionary text. The catalogue supplies independent evidence in the interface. Its labels distinguish oracle, bronze, Spring and Autumn, Warring States, seal and clerical writing. A label alone does not date an individual inscription or establish direct descent between two specimens. [Model](../radial/historical_glyph.py) · [EVOBC](https://huggingface.co/datasets/HaisuGuan/EVOBC)

The output alphabet contains all sixteen possible black-and-white 2 × 2 patches. Write their four pixels as spins \(s_i\in\{-1,1\}\), in row-major order. The compact head produces four fields \(a_i\) and two neighbour couplings \(h,v\) at each position. The categorical distribution has logits

$$
L(s)=\sum_{i=0}^3 a_i s_i +h(s_0s_1+s_2s_3)+v(s_0s_2+s_1s_3).
$$

All sixteen symbols have probability 1/16 at neutral fields. For any desired symbol \(t\), choose \(a_i=\lambda t_i\) and \(h=v=0\). Flipping any pixel from \(t\) decreases its logit by \(2\lambda\). The probability of the chosen patch is \((1+e^{-2\lambda})^{-4}\), which tends to one. Every symbol can therefore win. The six features are linearly independent modulo constants since their expansions contain disjoint nonconstant Walsh monomials, orthogonal under the uniform measure. Six fields span a six-dimensional family of log odds inside the fifteen-dimensional simplex. This limits which *mixtures* of patches the decoder can express. The one-hot symbol codes are equidistant; the actual patches have different Hamming distances. The sigmoid is recovered for each independent bit when the couplings vanish.

| Decoder | Parameters | IoU on new specimens of trained families | IoU on entirely held families |
|---|---:|---:|---:|
| Modern ink copied | 0 | 0.2065 | 0.2000 |
| Category-average ink | empirical table | 0.1590 | 0.1584 |
| Four independent pixel logits | 2,392,532 | 0.3527 | 0.2601 |
| Sixteen categorical logits | 2,392,928 | 0.3549 | 0.2608 |
| Six fields, smaller encoder and projection | 877,910 | 0.3457 | 0.2601 |

Each neural arm saw the same 3,175 training character/category pairs from 1,024 families, with 3,000 updates of 64 presentations on one RTX 4090 D. The evaluation uses 3,175 separate specimens from those families and 391 specimens from 128 entirely reserved families. Exact reserved target rasters were removed from the training alternatives. Foreground intersection over union (IoU) is averaged within each family, then over families. The conventional and full categorical models differed by 0.00072 IoU on unfamiliar families (paired 95% interval −0.00441 to 0.00591). The compact head used 63.3% fewer parameters than the full head. Its held-family difference was −0.00065 (−0.00673 to 0.00544). The reduction includes a narrower encoder and projection. Changing only the final 32-channel projection from 16 scores to six saves 330 parameters. The Qwen language backbone remains part of the cost of free conversation. [Registered fits](../research/historical-glyph-compact.md) · [Evaluation and intervals](../evidence/multimodal/historical-glyph/evaluation.json)

On unfamiliar families the compact drawing was closer in pixel overlap to the correct specimen than to a same-category different character 62.3% of the time, counting ties as half. It scored 62.3% against a different category of the same character. On familiar families a direct copy of the training specimen reached 0.3549 IoU. Many authentic variants differ visibly even within a category. No palaeographer assessed the recognizability or dating of these predictions. The three runs used one random seed. [Specimen selection](../research/historical_glyph_data.py) · [Fit receipt](../evidence/multimodal/historical-glyph/compact-fit.json)

## Asking about a character

The named catalogue has 10,878 entries. It can supply source specimens, the first corresponding Shuowen entry, an English Unihan definition and an attributed Wiktionary formation excerpt, subject to availability for the character. The desk attaches the pictured *source specimens* to the first free question. The language model generates the reply. In the original live example the visitor asked what the early 山 resembled and requested an English translation. The model answered “「山」的早期字形像三座山峰。” Its reply omitted the English, even though the visible Unihan field included it. [Actual conversation and token IDs](../evidence/multimodal/historical-glyph/local-browser.json) · [Screen capture](../evidence/multimodal/historical-glyph/chat.png)

On an initial 12 held families, the decoder read the entire set of source categories on eight pages, versus zero without the page. Neither input produced a fully supported formation explanation. On a second disjoint 12, giving the decoder the displayed source text together with the same picture increased correct category sets from 6 to 9. Both conditions earned two complete explanations. One model reviewer familiar with the experiment judged anonymous outputs before joining the conditions. The sample is small and upstream exposure to these public texts is unknown. The image-only presentation remains the default for free questions. [First evaluation](../evidence/multimodal/historical-glyph/reading-review.json) · [Second evaluation](../evidence/multimodal/historical-glyph/dual-review.json) · [Original answers](../evidence/multimodal/historical-glyph/dual-outputs.json)

All 192 output images from 32 typed inputs and six categories agreed pixel for pixel between the exported browser kernel and PyTorch. A separate public-site check submitted both typed 山 and uploaded ink for 休. The historical catalogue weights and specimens are available under CC BY-NC-SA 4.0; source text and fonts carry their respective notices. [Browser replay](../evidence/multimodal/historical-glyph/browser-kernel.json) · [Typed and uploaded examples](../evidence/multimodal/historical-glyph/public-browser.json) · [Licences](../docs/glyphs/licenses.txt)

### Looking up components

The source graph contains 15,305 links from 7,468 displayed Shuowen entries to their components. Each link comes from the entry with the same catalogue identifier and quoted wording. A parsed phono-semantic component receives a phonetic or semantic label when the wording also records the corresponding marker. Other components have an untyped link. For 清, the links lead to 青 (phonetic) and 水 (semantic). Select **首问附上字书构件关系** to include the displayed labels explicitly in the first message. The records for the bilingual evaluation and default screenshot use only the pictured page. The graph assists source inspection; the joined labels are supplied evidence. [Explore 清](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=清) · [Actual graph-assisted question and generated answer](../evidence/multimodal/historical-glyph/component-browser.json) · [Graph export](../research/export_historical_components.py)

## Bilingual dictionary reading

Choose **读字书原文与英译** in the GPU or CPU chat to ask the same vision–language backbone for an edition reading. Only 888,497 parameters were updated. A single pass through 803 pictured source entries comprised 201 updates and 21,229 supervised tokens. On 24 other families we changed the wording of the request, kept the reference visible on the page, and compared the previous general chat with the fitted reader. Neither complete edition field of any of the 24 sources occurred as an entire field in training. Each score below counts a free reply containing the requested wording. The English criterion accepts any one complete comma- or semicolon-delimited dictionary gloss. This measures presence, so additional wrong material can still occur. One model seed and public-source pretraining limit generalization. [Protocol](../research/historical-bilingual-reading.md) · [Outputs and token IDs](../evidence/multimodal/historical-glyph/bilingual/outputs.json)

| Reading task, 24 unseen families | Previous chat | Fitted reader | Fitted reader with a different picture |
|---|---:|---:|---:|
| Complete Shuowen field | 4 | 9 | 0 |
| At least one listed English gloss | 8 | 22 | 0 |
| Both in the same reply | 0 | 9 | 0 |

The paired difference on both fields was +37.5 percentage points (descriptive 95% family-bootstrap interval +20.8 to +58.3). All 24 fitted matched-page replies ended at EOS. In the normal browser interface, the model returned “依人小鳥也。从小、隹。讀與爵同。” and “sparrow” for 雀. The screenshot uses the first joint success in test order whose complete English field consists of one word. On 絡 its English wording was correct but it substituted 渥 for 漚. The source, model digest, complete output tokens and stopping condition were verified against the saved test run. [Actual screenshot](../evidence/multimodal/historical-glyph/bilingual/browser.png) · [Independent score replay](../evidence/multimodal/historical-glyph/bilingual/recount.json)

The adaptation took 71.5 seconds from the start of the optimization loop through weight saving. Its peak allocated GPU memory was 7.47 GB and the whole-board counter increased by 17.47 kJ (0.00485 kWh). Preparing the book pages, restoring the pretrained model, evaluating it, and running the host have additional costs. The cost of that measured GPU electricity at a tariff of *p* per kWh is 0.00485 × *p*. The pretrained decoder is a separate investment. [Fit and resource receipt](../evidence/multimodal/historical-glyph/bilingual/fit.json)

## Training another checkpoint

From the training checkout, the six pinned EVOBC parquet shards live in the adjacent ILM-Etym data tree. The preparation tool requires PyArrow, OpenCC, fontTools and Noto Sans CJK. The original reservation and its specimen fingerprints are preserved in the repository. With those same sources, reconstruct the input tensors and train a candidate into a fresh directory. The GPU visibility setting should name the one card available to this project.

```sh
python -m research.historical_glyph_data
python -m research.train_historical_glyph --compact --run-dir .local/multimodal/experiments/compact-replay
```

The general chat has a separate resumable intake for new readings, book pages and bilingual examples. Each delivery compares its candidate against the current adapter. [Data formats and continual training](vision-chat.md)
