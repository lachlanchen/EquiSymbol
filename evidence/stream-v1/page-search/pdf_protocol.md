# A research article as a picture book

Can the installed reader answer a question about an ordinary technical PDF? This is a six-question deployment exercise, separate from the main paired comparison. The questions were written after reading the article and before fitting the search model. They are examples from the authors' paper, with prior knowledge of the selected subjects and possible overlaps with earlier model work. This cannot establish generalisation to new subjects.

[Source, 174 pages](https://github.com/lachlanchen/ImagizedLanguageModel/blob/fdc5fb7c/publication/ilm-nature/versions/2026-12-26-4b8cc75e/reading.pdf) · SHA-256 `609e04dab5d9623362a7c0734b44913a99df825d6cf5079eeb3a7818cef1bafa`

| Question printed for search | Source page | Requested answer |
|---|---:|---|
| In the table about checking the same 96 regions, what is the joint count for the extra spelling check? | 11 | 1,193 |
| With predicted spelling, how many of the 64 historical pages had both sets of drawings in the right order? | 50 | 12 |
| 从篆字照片预测部首再生成释义时，两位评阅者各自认可了几个完整的意思？ | 112 | 5 |
| How many words did the Egyptian lemma disambiguation reader see in training? | 118 | 64,522 |
| Which two dictionary headwords illustrate the mistakes in sentence editing about word origins? | 129 | Honduras and Huevos |
| 图示的中文用例到英文释义实验，在训练数据里有多少个词头对应多个图示词义？ | 169 | 1,901 |

Read the whole PDF through PDFium from local storage. Keep the original page order. The index receives raster images only. Count the rank of the named source in the full book, also in the six-page subset, with earlier physical pages winning equal scores. A source elsewhere could be sufficient for the answer. Keep that distinct from finding these six pages.

Ask each question through the installed CLI with Ink for at most 192 decisions, using the full volume. Test a fresh cache on the first query and reuse it for the others. Match the first query to a new browser process running on the shortened public checkout. Check the actual selected page, displayed image and the entire answer packet. Keep all observed stops. Separately, ask the same questions while giving Ink just the indicated source image, using the same limit. The index never sees key pages, answers or PDF text as cues. Keep returns with either route, including wrong answers. Inspect chosen and supplied pages individually, reporting reader identity, uncertainty and mistakes.

This exercise uses the frozen terminal reader. It has no role in choosing a weight or threshold. Index byte counts exclude the images, reader weights, question vectors, query scratch space and file header. The cropped patch links show how a page wins a search. They cannot by themselves explain what a language model will say about that page.
