# Reading a pictured explanation of a Chinese character

EquiSymbol can take a page image and a question in the ordinary chat. On an oracle form from the CUHK database it identified 休 and subsequently gave the wrong component analysis. Reading an explicit explanation from an image is a different task. We evaluated both on the same deployed weights. [Oracle-form chat](../evidence/multimodal/http/character.json) · [Local chat and image upload](vision-chat.md)

We reserved 24 families from Atsushi Ochiai's 《甲骨文小字典》. Each head and its labeled formation field had a verified address in the local EPUB. The questions and held answers were excluded from the local book fit. Upstream exposure in the pretrained decoder is unknown. We re-typeset the head and surrounding entry fields as an image. The EPUB's historical-glyph substitution font was unavailable. A hollow square marks each such span. The readable historical explanation remains in the printed Chinese text. These are page excerpts rendered for this experiment. [Source addresses and image hashes](../evidence/multimodal/reference-books/pictured/sources.json) · [Input procedure](../research/vision_formation_pages.py)

For each question the deployed model received the corresponding entry, another family's entry, or no image. Every condition used the same question asking the reader to explain the depicted form and acknowledge missing evidence. A single model reader familiar with the preceding study compared each shuffled answer with the edition. There were 64 distinct visible head–answer cards across 72 generated answers. The scorer joined anonymous votes to conditions after the ballot was fixed. [Protocol](../research/vision-formation-pages.md) · [Complete answer hashes](../evidence/multimodal/reference-books/pictured/freeze.json)

| Evidence supplied | Complete | Partial | Incorrect | Declined |
|---|---:|---:|---:|---:|
| Corresponding entry | 11 | 9 | 4 | 0 |
| Different entry | 0 | 0 | 1 | 23 |
| No image | 0 | 7 | 10 | 7 |

The corresponding entry gained 11 complete explanations and lost zero against exchanged entries. The paired 95% bootstrap interval was 25.0 to 66.7 percentage points across 24 families. The first complete answer in source order described the bundle of fibres and dots in 率. The first incorrect answer, for 鼻, repeated the head without giving the components. On 北 the model identified two back-to-back human figures. A second request through the normal browser interface reproduced that answer on GPU. The test measures reading and explaining an explicit source. Its 24 families had already been examined in the preceding closed-book study, and the votes reflect one model reader's interpretation of one edition. [Ballot and paired counts](../evidence/multimodal/reference-books/pictured/meaning.json) · [Browser replay](../evidence/multimodal/reference-books/pictured/browser.json)

In the preceding closed-book test the deployed weights and the further book-adapted weights each earned zero complete explanations. Partial explanations increased from 7/24 to 9/24. The later candidate received better reference likelihood and higher short-answer test F1 but missed the pictured-translation and unit-conversion retention requirements. [Closed-book votes](../evidence/multimodal/reference-books/meaning.json) · [Deployment decision](../evidence/multimodal/reference-books/decision.json)
