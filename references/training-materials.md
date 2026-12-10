# Sources for the bilingual visual-language model

| Material | Use in the experiment |
|---|---|
| Public radial design conversation, source archive and ILM visual-language research | Motivated the equidistant identity representation and the trainable map between language states and physical ink. The source inventory covers 725 archive members. [Conversation](conversation.md) · [Archive inventory and missing v4 attachments](materials.md) |
| MiniMind | Supplies a compact reference and an independently restored full-size ancestor. The compact model was trained on 157,468 examples. [Whole-model compression and reading results](compact-general-result.md) |
| PURO-2B v2 and Puro-Megatron | Supply the late checkpoint averaging comparison and the distinction between active GPU time and training cost. [Paper, code and cost accounting](puro-and-single-card.md) |
| Qwen3-VL-2B-Instruct | Supplies the pretrained bilingual decoder, image encoder and tokenizer. [Pinned original release and local file digests](../evidence/multimodal/assets.json) |
| ChartQA and the illustrated subset of ScienceQA | Supply 4,095 chart and 3,007 illustrated science training questions with their original images. [Preparation counts](../evidence/multimodal/data.json) |
| OPUS-100 English–Chinese, Dolly and Chinese Alpaca | Supply 4,096 translations and 2,048 instruction examples per dialogue language. Half of the translations by a fixed hash selection (2,072 actual examples) present the source sentence only as printed pixels. Dolly contains human-written instructions and responses. Chinese Alpaca includes synthetic instruction data. [Data preparation](../research/vision_data.py) |
| Kyoto University’s Shuowen images as distributed by CODH, and WikiText-2 | Supply the second delivery of 1,024 original seal photographs with dictionary entries and 1,024 English Wikipedia passages. Source-family and article holdouts are local to this study. [Source digests](../evidence/multimodal/book-sources.json) · [Transfer protocol](../research/vision-transfer.md) |
| Belebele | Supplies 64 aligned English and Chinese reading questions, each presented in two option orders. Its original wording is reserved for evaluation. [Source selection](../research/compact-reading-protocol.md) |

Local PDF, text, Markdown and supervised image/question files can be added to the same trainer. Historical reference archives, official test splits, synthetic instruction pairs and user-supplied book pages have distinct provenance and uses. [Continual training instructions](vision-chat.md)
