# Tenfold compression studies

[Results in English](../../references/tenfold.md) · [中文](../../references/tenfold.zh.md) · [Paper](../../paper/tenfold.pdf)

## Run the complete weights

From the repository root, install PyTorch, NumPy, safetensors and the dependencies in `research/story-requirements.txt`. The CPU CLI reads the tokenizer and trained state from the specified local directory. The [browser story writer](https://lachlan.lazying.art/EquiSymbol/?model=micro) runs the same student using JavaScript.

```sh
python -m radial.story_runtime "Mia opened the red box." --model docs/micro/model
python -m radial.factored_minimind "请写一句关于秋天的短诗。" --model models/minimind-factored
```

## Models and corpora

- TinyStories preparation uses the pinned original train and validation files. Run `python -m research.story.data` and `python -m research.extended.data` to reproduce the 8,192-symbol stream, then `python -m research.tenfold.data` for the fresh reservation. The text-only tokenizer and frequency layout are fitted to training. Each of the three original comparison models can be restored from the [previous release](https://github.com/lachlanchen/EquiSymbol/releases/tag/equisymbol-story-v1). Extract the radial, flat and capacity archives into `.local/extended/final-radial`, `final-flat` and `final-capacity` respectively.
- Use the WikiText-2 raw train, validation and test parquet files in `.local/wiki/`. Expected names and SHA-256 values are in `research/sweep.py::WIKI_PINS`. The secondary panel uses unique 512-byte prefixes of test articles. [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1)
- Check out the [official MiniMind repository](https://github.com/jingyaogong/minimind) in `../minimind` at `858008eb98da4428f78053a1cc4d3a3bd5973629`. Download `full_sft_768.pth` from the [original model release](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91) and set `EQUISYMBOL_MINIMIND_WEIGHTS` to the file. It is used as a teacher and comparator; the released students can be served independently.
- Obtain `pretrain_t2t_mini.jsonl` using `hf download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl --repo-type dataset --revision 312afb4f76391145c6902f765bb51691c09a12f5`. The data builder reads that standard Hugging Face snapshot and fetches 24 disjoint 2 MiB ranges from the publisher's SFT file. The source manifest records all exact inputs. The corpus card lists Apache-2.0 and CC BY-NC 2.0. [Publisher's dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)
- Belebele data are downloaded and authenticated by `python -m research.tenfold.belebele reserve`. The remote source is pinned. English and Simplified Chinese share all selected passage and question addresses. [Official dataset](https://huggingface.co/datasets/facebook/belebele)

## Training and scoring

Set `CUDA_VISIBLE_DEVICES` to one GPU. Use a separate checkout for a fresh reproduction, retaining the published measurements for comparison. The story trainer resumes existing runs; in a clean reproduction move the six published `evidence/tenfold/*-fit.json` receipts to a separate comparison directory before starting. The prior 10.54M checkpoint and the three original controls are required for teacher supervision and evaluation.

```sh
python -m research.tenfold.check
python -m research.tenfold.dialogue_data
python -m research.tenfold.belebele reserve
python -m research.tenfold.train
python -m research.tenfold.evaluate
python -m research.tenfold.dialogue_train
python -m research.tenfold.dialogue_eval
python -m research.tenfold.belebele score
python -m research.tenfold.package
python -m research.tenfold.distribution
python -m research.tenfold.serving
python -m research.story.browser_check docs/micro/model evidence/tenfold/browser-parity.json
python -m research.tenfold.recount
python -m research.tenfold.report
python paper/build_tenfold_report.py
```

The neural jobs run sequentially on one GPU. The selected micro checkpoint is determined before the first new story or factual result is read. The bilingual fit uses its final step. The public release includes the complete compressed checkpoints, all runs' objective traces, the held document and pair measurements, and CPU and browser restore checks. External corpus IDs and original text hashes permit source lookup without copying conversations into the result ledger.

