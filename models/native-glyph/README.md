# EquiSymbol Native Glyph LM

A 21,053,056-parameter visual language model trained from a random initialization on one RTX 4090 D. One transformer reads text and projected image patches. Its output gives a probability for each of 6,400 tokens and predicts a small grayscale ink tile at each decoding step. Text and image questions use the same weights.

## Current release

The current weights contain 21,053,056 parameters (42,935,144 bytes). One RTX 4090 D trained the last four decoder blocks for 15,042 additional updates in 459.8 seconds, bringing the cumulative total to 265,386 updates and 870,425,295 target positions including repeats. The final stage used 160,422 English and 80,224 Chinese question presentations. On alternating updates a frozen copy of the previous EquiSymbol model supplied a distributional target alongside the original supervision. Inference uses one decoder. SHA-256 `80333a087ae1c19190cefd97c9c031e8e629e410a9c208e7a0c77ed20cbf9a00`. [Live chat](https://lachlan.lazying.art/EquiSymbol/chat/) · [Weights](model.safetensors) · [Training receipt](../../evidence/native-grounded-v1/fit.json) · [Release decision](../../evidence/native-grounded-v1/decision.json)

| New reading panel | Previous exact | Current exact | Current with exchanged passage | Paired gain, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| English MLQA, 32 articles | 5/64 | 14/64 | 0/64 | +14.1 (6.3 to 21.9) |
| Chinese CJRC, CMRC and MLQA, 32 articles | 4/64 | 7/64 | 0/64 | +4.7 (−1.6 to 10.9) |

Each article supplied two questions. The new model answered both exactly on one of 32 articles in each language. Chinese coverage included 27 judicial documents, four CMRC articles and one MLQA article. On the previously evaluated diagnostic panel, English rose from 0/64 to 19/64 and Chinese from 12/64 to 15/64. [Fresh panel and uncertainty](../../evidence/native-grounded-v1/reading/result.json) · [Earlier panel, including misses](../../evidence/native-grounded-v1/old-reading/result.json)

All 11 prespecified retention limits passed. On the previously evaluated translation sets (64 sentences per direction and collection), mean sentence chrF2 into English/Chinese was 0.302/0.153 on OPUS and 0.191/0.070 on FLORES. The model read 2/32 numbers in an unfamiliar font and gave 0/16 complete intact dictionary explanations. It scored 270/1,172 on length-normalized ARC-Challenge multiple choice, compared with 298/1,172 when the question was omitted. It answered 0/100 free arithmetic problems exactly. [Retention](../../evidence/native-grounded-v1/retention/result.json) · [General capability comparison](../../evidence/native-grounded-v1/general/summary.json) · [Real browser examples](../../evidence/native-grounded-v1/public-reading/result.json)

On the pictured entry for 洼 the model returned 水 as the meaning component and 尃 as the sound component. The edition gives 圭 for the sound. On the earlier two-question reading panel, it correctly paired the two supplied reference answers with their questions on 57/64 articles. On 31 of those 57, neither freely generated reply matched its reference. Of the 94 incorrect free answers, 70 occurred verbatim in the passage. [Live character reply](../../evidence/native-grounded-v1/browser/public-character.json) · [Answer assignment and free generation](../../evidence/native-grounded-v1/binding/README.md)

## Previous midpoint release

The previous weights incorporated 250,344 cumulative training updates and 849,633,726 predicted token positions, including repeated exposures. We trained all model weights starting from random initialization. The final export is the arithmetic midpoint of two checkpoints from that training trajectory. Inference evaluates a single decoder. The 42,935,168-byte safetensors file has SHA-256 `f7ce6494cd6907b65d86ef8ccd2a96dde48bfa470550133f3e5bb4dbbda9d341`. [Previous trained weights](https://github.com/lachlanchen/EquiSymbol/blob/7fe067efa5a4234cd3693c6be9a532aff0f16bc7/models/native-glyph/model.safetensors) · [Previous release record](../../evidence/native-balanced-v1/deployed-release.json) · [Independent browser/Python comparisons](../../evidence/native-glyph-v1/browser-midpoint-250344/parity.json)

| Fresh translations, 64 pairs per collection | Conversation checkpoint | Midpoint checkpoint |
| --- | ---: | ---: |
| OPUS-100 into Chinese | 0.066 | 0.138 |
| OPUS-100 into English | 0.196 | 0.267 |
| FLORES-101 into Chinese | 0.048 | 0.074 |
| FLORES-101 into English | 0.169 | 0.193 |

These numbers are mean sentence character F2 on free generation. All four paired 95% bootstrap intervals for the change exclude zero; all 256 translations differ from the complete reference. Mean reference loss on 13 general Chinese conversation trees moved from 4.95 to 4.81 nats per token. The dialogue and vision panels had been used previously. [New translation panel](../../evidence/native-balanced-v1/data.json) · [All four intervals and retention measures](../../evidence/native-balanced-v1/selection.json)

On 32 English and 32 Chinese held articles, with two questions each, this model generated 0/64 and 12/64 exact answers. Exchanging the passages yielded zero in both languages. The full bilingual training checkpoint generated 15/64 in each language and exceeded the allowed general Chinese dialogue loss. Both checkpoints can be downloaded for independent use. The released model gave zero complete explanations on 16 intact pictured dictionary entries. On ARC-Challenge it selected the correct option on 258/1,172 science questions with length normalization. [Article answers](../../evidence/native-balanced-v1/article-answers.jsonl.gz) · [Pictured dictionary checks](../../evidence/native-balanced-v1/transfer.json) · [Science scores](../../evidence/native-glyph-v1/arc-challenge/midpoint-250344/result.json) · [Bilingual checkpoint and instructions](https://github.com/lachlanchen/EquiSymbol/releases/tag/native-bilingual-250344)

In the earlier browser release, the midpoint gave the founding year “1997年” from the CMRC passage about 零食物语. Swapping the passage changed its answer to “18世纪”. Its first miss on that article named Chinese cities when the question asked for Japan. There were no exact English gains to display; the first English miss is included. On an original picture of the dictionary entry for 洼 it read the meaning component 水, but supplied 央 for the printed phonetic 圭. [Browser article replies and screenshots](../../evidence/native-balanced-v1/public-reading/result.json) · [Dictionary page and actual reply](../../evidence/native-glyph-v1/browser-midpoint-250344/public-character.json) · [SQuAD source](https://rajpurkar.github.io/SQuAD-explorer/) · [CMRC 2018 source](https://github.com/ymcui/cmrc2018)

## Run the checkpoint

The public chat downloads the authenticated release and generates answers in a WebAssembly worker on the visitor's device. It accepts typed conversation and an attached picture. The character desk can pass its displayed source page as the image. On six English, Chinese, multi-turn and pictured inputs, the 94,000-update browser implementation matched every Python-generated token and stop decision. The first held three-digit image produced `483`. On the different-typeface image of `6037` the same checkpoint returned `6030`. One predicted ink intensity differed by one grayscale level over the six complete responses. [Open native chat](https://lachlan.lazying.art/EquiSymbol/chat/) · [Paired responses and pixel errors](../../evidence/native-glyph-v1/browser-94000/parity.json)

On the pictured dictionary entry for 洼, the edition gives 水 as the meaning component and 圭 as the sound component. The 94,000-update model instead answered 足 and 卒. On the full ARC-Challenge science test it selected the right answer on 249 of 1,172 questions with length normalization (21.2%, against 25.0% expected for uniform guesses). [Actual pictured reply](../../evidence/native-glyph-v1/browser-94000/public-character.json) · [All science scores](../../evidence/native-glyph-v1/arc-challenge/step-94000/result.json)

At 184,140 updates the released backbone read the semantic component 水 on the pictured entry for 洼, but gave 湯 for its phonetic component. The edition gives 圭. On 16 intact held entries the model produced zero fully correct formation-and-script answers. [Original terminal browser reply](../../evidence/native-glyph-v1/browser-184140/public-character.json)

From the repository root, run the following commands with the project dependencies installed.

```bash
python -m radial.native_chat 'Why does rain fall?' --limit 64
python -m radial.native_chat 'Read the number in the image.' --image page.png --ink answer.png
python -m radial.vision_service
```

The browser accepts typed questions and one picture per conversation. The answer panel displays the actual generation, predicted ink, stopping reason and checkpoint step. On the training workstation it uses the latest fully written native checkpoint. Other installations use the portable checkpoint distributed here. [Open local chat](http://127.0.0.1:8182/?model=native)

## Architecture and training

Eight causal transformer blocks use a width of 512. A learned linear projection reads a token's 16 × 8 glyph template alongside its token embedding. A 16 × 16 strided convolution encodes an uploaded grayscale picture on a 384 × 160 canvas. The autoregressive head predicts one of 100 groups and one of 64 slots within that group. A group-specific rank-32 correction lets the slot probabilities depend on the group. At zero hidden state the group and slot probabilities are uniform, yielding probability 1/6400 per token. Training changes both factors with context. All neural weights, including the language backbone, image projection, and output, receive gradients. MiniMind2 supplied the tokenizer vocabulary and text corpus. The program restores zero upstream neural parameters.

The training source includes 339,389,076 Chinese and English pretraining tokens. The supervised mixture includes dialogue, parallel translations, book passages, pictured dictionary entries, charts, science questions and printed numbers. Development data and training data have separate manifests. Some instruction datasets include synthetic examples. The public datasets retain their original terms. [Source inventory](../../evidence/native-glyph-v1/sources.json) · [Training design](../../evidence/native-glyph-v1/protocol.md) · [Tokenizer attribution](NOTICE.txt)

The training launcher binds one card by its physical UUID. Optimizer state, source-code digests and a deterministic batch cursor allow exact continuation of the schedule. A checkpoint is written on a graceful stop. Prepared sources are private local inputs. On a workstation with these sources, run `python -m research.native_glyph_data` to verify them and build the glyph table, then `deploy/run-native-glyph.sh` to train. Development records and the optimizer reside under `.local/native-glyph-v1/`.

## Early checkpoint

The early checkpoint at update 10,000 had seen 40,179,846 target tokens. Its next-token loss on 16,384 reserved text targets fell from 9.090 to 3.920 nats. Its greedy reader returned 15/32 complete held three-digit numbers in familiar typefaces, versus zero against the cyclically exchanged labels. The same checkpoint returned 0/32 complete four-digit numbers in an unfamiliar serif typeface. It missed both component roles on all 16 intact Duan pages. On the translation sample it returned zero exact sentences in either direction, with mean character F2 of 0.012 into Chinese and 0.137 into English. These results limit its use as a general assistant. [Frozen generations](../../evidence/native-glyph-v1/transfer-10000.json) · [Development history](../../evidence/native-glyph-v1/development/)

The default CPU decoder reuses attention keys and values. On eight fixed prompts, including six pictures, all tokens, stop decisions and output pixels matched full-prefix decoding. One CPU thread took 2.27 seconds with reuse and 13.30 seconds with full-prefix decoding over the eight requests. Each response can expose the chosen token's group probability and conditional slot probability. [Paired times and outputs](../../evidence/native-glyph-v1/decode-parity.json)

![Native chat returning its checkpoint, generated text and ink for a held image](../../evidence/native-glyph-v1/desk/chat.png)

The screenshot uses the first preselected four-digit transfer image. At step 11,000 the reader answered “895” for “6037”. [Browser request and output hashes](../../evidence/native-glyph-v1/desk/reply.json)

A second browser check used the first three-digit image in the original development order. At step 40,000 the model returned `483` for that image and stopped. It read 29/32 numbers across the complete development panel at that step. These numbers had been excluded from numeric training. The two development typefaces occurred in training. [Browser screenshot](../../evidence/native-glyph-v1/desk-first-development/chat.png) · [Submitted image and returned symbols](../../evidence/native-glyph-v1/desk-first-development/reply.json)

A separate human-dialogue stage begins after the base run reaches its terminal checkpoint. It has 52,151 training replies in 8,869 conversations and 4,736 validation replies in 700 separate conversations. The registered comparisons include source-conditioned answer likelihood and retention of free reading and translation. [Data and split counts](../../evidence/native-glyph-v1/dialogue-data.json) · [Decision criteria](../../evidence/native-glyph-v1/dialogue-protocol.md)

## Train on additional material

The public continuation command trains all 21,053,056 parameters. Supply UTF-8 JSONL files with separate training and validation sources. Each line can contain a `text` document, or alternating `messages` with `role` and `content` ending in an assistant response. An optional `image` path is relative to the JSONL file. An optional `group` identifies the original book, article or dialogue so the loader can reject shared groups across splits. Longer documents and responses are divided into consecutive target windows. Every target token contributes to training, including the end of the original document or answer.

```bash
python -m radial.continue_native --train train.jsonl --validation dev.jsonl \
  --output runs/my-material --device cuda:0 --updates 2000
python -m radial.native_chat 'What does this page say?' --image page.png \
  --checkpoint runs/my-material/checkpoint
```

The trainer keeps the optimizer, source hashes and completed step in the output directory. Rerun the same command with a larger total update count to continue, or use the exported checkpoint as `--initial` for a new collection. The exported model reports loss on up to 64 fixed validation windows, measured after weight serialization. Text, images, labels and generated weights stay on the machine running the command.
