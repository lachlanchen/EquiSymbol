# EquiSymbol Vision Chat

EquiSymbol accepts free-form messages in English and Chinese, with up to four images in the conversation. A Qwen3-VL-2B-Instruct decoder generates the reply token by token. Each reply records the generated token IDs, stopping condition and local adapter SHA. **Live training** shows completed optimizer updates and examples from the running trainer. The local service uses CPU while the trainer owns the card. With the workstation service configuration, a request can lease idle GPU 0. The GPU worker exits after returning the answer and releases its weights and CUDA context. Generation details record which device computed each reply. The workstation chat runs on loopback. [Open the local chat](http://127.0.0.1:8182/) · [Original Qwen model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

On lachlanserver, both links open in a browser. The direct chat accepts new prompts. The desktop link shows the same application in the shared review window. [Local chat](http://127.0.0.1:8182/) · [Live noVNC desktop](http://127.0.0.1:6178/vnc.html?autoconnect=1&resize=scale&path=websockify)

For a Chinese reading question, attach a page and ask in your own words. Follow-up messages in the same conversation can use that image. The current model answered both questions exactly on 38 of 64 reserved pages, compared with 15 before the latest update. [Evaluation and examples](paired-page-reading.md)

[Open the character desk](https://lachlan.lazying.art/EquiSymbol/glyphs/) for local browser glyph inference. For language generation, visitors can run [the Colab notebook](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Vision_Chat.ipynb), or use their own installed service. Open the service’s `/glyphs/` page and choose **读字书原文与英译** for a pictured bilingual source. The general chat supports arbitrary text prompts and images. [Bilingual evaluation](historical-glyph.md#bilingual-dictionary-reading)

## Run the accepted checkpoint

From a Linux checkout, install the environment and start the normal chat API. The serving installer downloads the pinned Qwen backbone and verifies it against the published hashes. The adapter and typeset alphabet ship with this repository. Open the local address printed by the server.

```sh
python -m pip install -r requirements-vision.txt
python -m research.multimodal_assets --serve-only
python -m radial.vision_service
```

The checked workstation uses the supplied socket-activated service. To allow GPU leasing when starting the server manually, set `EQUISYMBOL_CHAT_GPU_INDEX=0`. When the card is busy, the same checkpoint answers on CPU.

## Train and continue

From this checkout, use Python with PyTorch, Transformers 4.57, torchvision, Pillow, requests, PyArrow, NumPy and safetensors. Install the vision dependencies with `python -m pip install -r requirements-vision.txt` in the chosen PyTorch environment. The checked workstation pair was Torch 2.11.0 and torchvision 0.26.0. The local application uses FastAPI, Pydantic and Uvicorn. Set `EQUISYMBOL_ILM_ROOT` when the ILM corpus is outside the checkout's parent directory or the adjacent ImagizedLanguageModel repository.

```sh
python -m research.multimodal_assets
./deploy/train-vision.sh
```

On a standalone checkout the trainer installs the pinned OPUS-100, Dolly and GPT-4 Chinese Alpaca files under `.local/multimodal/raw/`. An adjacent ILM checkout reuses its verified corpus copies. The trainer prepares the initial charts, illustrated science questions, English–Chinese translation pairs and English/Chinese dialogue. After an interruption the same command restores optimizer state and parameters from the most recent saved update. The terminal window is named `equisymbol-train:vision-continual`. When the queue is empty, it releases CUDA. Installed service definitions are under `deploy/`. The default service files use a checkout in `~/ProjectsLFS/RadialSpacesLearning` and the Python interpreter at `~/miniconda3/bin/python`.

To reproduce the original 3,824-update comparison from the unadapted backbone, use `python -m research.vision_reproduce .local/primary-replay` after preparing the training data. The replay shares verified input files and writes its own optimizer state, candidate weights and evaluation files in the destination. Use `--prepare-only` to check the paths without starting a fit.

To supply additional material, pass local files to the intake command. Each JSONL row has a `prompt`, an `answer` and an optional `image` path relative to the JSONL. Plain text yields passage-continuation targets. PDF text blocks yield cropped page images paired with the embedded text. A scanned PDF with no text layer needs a separate transcription. PDF intake uses PyMuPDF. Training material, optimizer state and private development rows stay under `.local/multimodal/`.

```sh
python -m research.vision_intake examples.jsonl notes.txt book.pdf
```

A batch is divided into new training and development groups. Previous examples are mixed into later updates. Candidate and serving weights receive identical validation inputs. An accepted adapter is published atomically as `models/vision-chat/adapter.safetensors`. Every later round starts from the last accepted weights. Every result records its parent and corpus digests. Relative performance is measured against this specific predecessor. Each round can regress. The [training protocol](../research/vision-continual.md) describes the decision criteria, finite-alphabet probability law and upstream exposure limits.

## Visual language

The optical alphabet covers 134,307 of the 151,936 output rows. Each covered piece has an actual Noto Sans CJK image. A pooled shape vector contributes to input embeddings. On output, the decoder predicts a new 16 × 32 image at each step. Its spatial evidence also contributes to token probabilities. The ordinary chat transcript displays decoded tokens. For a locally trained checkpoint, **Predicted token shapes** displays the independent raster output, including its errors. Both pictures and text use the same decoder state. The alphabet and learning rules are in the [optical alphabet](../research/vision_alphabet.py) and [model implementation](../radial/vision_chat.py).


**Show symbol probabilities** records the lexical scores on each greedy step. The table gives the probability of the group of 64 rows, the probability of the emitted slot within that group, and their product. The interface checks that the recorded winners match the generated token IDs. This describes how the decoder selected the next token. Factual accuracy requires a separate check against the source.

### Answering from a page

Upload the page and ask a question in the normal chat. On image requests, **Generation details** identifies the selected adapter and the measured classifier score. Every reply is decoded from the model. The first newly correct pair in the 32-article evaluation was reproduced through the ordinary chat. [Page training and live example](grounded-page-training.md) · [Token and pixel record](../evidence/multimodal/page-utility/http.json)

### Lower-memory training

The running trainer can store the frozen text matrices in a lossless BF16 representation for a new delivery. Submit the incoming files with the storage choice. Each round records its setting alongside the data digest.

```sh
python -m research.vision_intake --weight-storage deterministic-packed examples.jsonl
```

This mode uses deterministic math attention, preserves each BF16 parameter bit and restores each frozen matrix for forward and backward. On the measured eight-update replay it reduced the allocated training peak from 5.88 to 5.20 GB against deterministic BF16. All eight sets of gradients, Adam moments and updated weights, plus six end-to-end free generations and their scores, matched. The packed steps took 1.60 times as long. Use `deterministic-bf16` for the corresponding unpacked calculation. The default `bf16` uses ordinary attention. These modes share a trainable adapter format. [Complete paired records](../evidence/multimodal/deterministic-storage/result.json)
