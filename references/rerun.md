# Reproduction

Run commands from the root after installing `research/requirements.txt`. A CUDA build of PyTorch is required for fitting. The CPU inference path uses the same weights. Supply exactly one visible GPU for each training command. Execute the study commands serially.

```sh
python -m pip install -r research/requirements.txt
python tools/fetch_data.py
CUDA_VISIBLE_DEVICES=0 python -m radial.train .local/Python-3.12.8.tar.xz --out .local/refit
PYTHONPATH=. python tools/replay.py .local/Python-3.12.8.tar.xz
CUDA_VISIBLE_DEVICES=0 python -m research.sweep .local/Python-3.12.8.tar.xz .local/wiki
CUDA_VISIBLE_DEVICES=0 python -m research.scale .local/wiki
CUDA_VISIBLE_DEVICES=0 python -m research.implementation .local/wiki
CUDA_VISIBLE_DEVICES=0 python -m radial.train .local/Python-3.12.8.tar.xz --out .local/flat --flat-control-only
python -m research.verify_router
python -m research.transfer .local/go1.23.4.src.tar.gz .local/wiki
python -m research.flat_transfer .local/flat .local/go1.23.4.src.tar.gz .local/wiki
python -m research.summarize
python -m research.report
(cd paper && pdflatex main.tex && pdflatex main.tex)
```

The study drivers resume from completed per-arm ledgers. To rerun from scratch, move `evidence/sweep`, `evidence/scale` and `evidence/implementation` to a new backup directory in a disposable checkout. The training script writes its run ledger under `evidence` even when a different weight directory is requested. A wall-clock budget changes the update count on different hardware. The public checkpoint records a separate training run with cosine learning-rate decay.

To repeat the historical integrity audit, download the [original release ZIP](https://github.com/lachlanchen/EquiSymbol/releases/tag/source-archive-2026-12-08) and run `python tools/audit_archive.py Yuniverse_Radial_ILM_All_Versions.zip`. The archive contains historical data formats and its own original scripts. Current inference loads safetensors, JSON, and fixed-type NumPy tables.

**Serving.** Start a single Uvicorn worker on a loopback address. `GET /healthz` returns the loaded weight digest. `POST /v1/next-token` accepts `prompt` and `k`. `POST /v1/completions` accepts `prompt`, `seed` and `max_new_tokens`. Completion also returns token IDs, the truncation count and whether generation reached EOF or the limit. Prompts are bounded at 16,384 UTF-8 bytes, conditioning uses the most recent 96 tokens and the output limit is 128 tokens. One request runs per worker; a busy worker responds with HTTP 429. Text may contain replacement characters when sampled pieces form invalid UTF-8. Applications can use the returned token IDs for exact attribution.

```sh
curl -s http://127.0.0.1:8178/healthz
curl -s http://127.0.0.1:8178/v1/next-token -H 'Content-Type: application/json' -d '{"prompt":"from collections import ","k":5}'
```

The [systemd template](../deploy/radial-spaces.service.in) gives the local deployment configuration. Set `@PROJECT@` to the checkout and `@PYTHON@` to its interpreter. The shipped service binds to loopback and its numerical validation covers one host. Multi-user internet service, reliability under sustained load, semantic correctness of generated programs, and production traffic SLOs have separate requirements.

With the service running and the flat control restored, run the [registered completion check](../research/completion-protocol.md) using the Python 3.12 grammar. This command compiles candidate code without executing it.

```sh
python -m research.completion .local/Python-3.12.8.tar.xz .local/flat --python312 python3.12
```

**Formal checks.** Use Lean 4.19.0 with mathlib at tag `v4.19.0`. Fetch the standard mathlib build cache from that checkout with `lake exe cache get`. Extract the original release ZIP and supply its `Yuniverse_Radial_ILM` directory as the second argument. The verifier compiles all distinct sources and queries the axioms of every named theorem. The original failures remain in their own records.

```sh
python tools/check_lean.py /path/to/mathlib4 /path/to/Yuniverse_Radial_ILM
```

## Lexical radial checkpoints and single-GPU confirmation

The executable English packages are `models/wiki32768-lexical-time` (12-second endpoint) and `models/wiki-lexical` (1,000 updates). Python uses `models/python-lexical` (1,000 updates). All are the preselected first seed. Each package contains its own tokenizer, two count tables, release hashes and safetensors. The 32k head has 1,454,045 trainable parameters. The API reads the `RADIAL_MODEL` environment variable at startup. The Python CLI accepts `--model`. English training data come from WikiText-2, derived from Wikipedia under CC BY-SA. [WikiText source](https://huggingface.co/datasets/Salesforce/wikitext) · [External scores and per-document raw losses](../evidence/parity/) · [Deployment check](../evidence/deployment-parity.json)

For a full training rerun use a disposable checkout. The scorer authenticates **all** final fits, so it needs the locally generated weights for every seed and control, including the time endpoints. The three release checkpoints suffice for inference. The training driver resumes a run when its per-fit receipt already exists. In the disposable checkout move the shipped `evidence/parity` directory outside the checkout before starting. The input fetcher and source reservation will recreate it. Retain the old release for comparing source hashes. A different GPU or software stack can change the 12-second endpoint and measured result.

~~~bash
python -m pip install -r research/requirements.txt
python tools/fetch_data.py
python -m research.parity_sources
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m research.parity screen
python -m research.parity_score
python -m research.parity final
python -m research.parity score
python -m research.parity_recount
python -m research.publication_tables
~~~

The fixed-update Python and English 2k models, together with the timed English 32k model, can be exported with `python -m research.export_parity python`, `python -m research.export_parity wiki` and `python -m research.export_parity wiki32768 --endpoint time`. The [sentence and completion protocol](../research/language-transfer-protocol.md) gives the BLiMP revision. The original BLiMP archive from the GitHub codeload tar.gz endpoint of alexwarstadt/blimp at that commit belongs at `.local/parity/blimp.tar.gz`. Use `python -m research.language_trial` in the environment with the release's Python 3.12 syntax checker. Its archive hash is checked before use.

## Pretrained language and passage reading

The backbone, head weights and prompt determine the result together. Run the commands below from the repository root. The asset downloader reuses the local Hugging Face cache when present. Training and scoring are serial single-device commands. To reproduce the registered token-level, span and two follow-up generation comparisons in a disposable checkout, run these stages in order.

~~~bash
python -m pip install -r research/requirements.txt -r research/reading-requirements.txt
python -m research.chat_assets
export CUDA_VISIBLE_DEVICES=0
python -m research.reading_trial fit
python -m research.reading_trial evaluate
python -m research.reading_audit
python -m research.span_trial fit
python -m research.span_trial eval
python -m research.constrained_trial
python -m research.bounded_trial
python -m research.reading_panel_recount
~~~

The TyDi reader fetches a pinned English-inclusive GoldP validation shard and selects English questions. Complete answer strings, token IDs or source offsets, stop reasons where applicable and paired scores accompany the released ledgers. The separate recount checks 3,840 follow-up answers and 144 interval estimates. [Dataset](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Recount](../evidence/reading/followup-recount.json)

For local reading, install the [socket unit](../deploy/radial-reading.socket) and [service unit](../deploy/radial-reading.service.in) into the user systemd directory, substituting the absolute checkout and Python interpreter paths. Enable the socket with `systemctl --user enable --now radial-reading.socket`. It binds to loopback, restores the verified model on demand, serializes inference and retires after 90 seconds without a request. The measured unit uses two CPU threads, a 5 GiB memory ceiling and zero swap. The three passage-reading POST routes are `/v1/bounded-answer`, `/v1/passage-answer` (original generated answer) and `/v1/span-answer` (conditional span). Open the [local chat desk](http://127.0.0.1:8179/) to send a conversation through `POST /v1/chat`. It accepts an alternating list of user and assistant messages ending in a user question. Start a general chat from the CLI with `python -m radial.chat 'What makes a rainbow?' --device cuda` on a free GPU. This exact readout uses the full base vocabulary.

~~~bash
curl -s http://127.0.0.1:8179/v1/bounded-answer -H 'Content-Type: application/json' -d '{"passage":"Mina received badge KT-72. Leo received badge MB-19.","question":"Which badge did Leo receive?"}'
~~~

[Experimental paper](../paper/radial-results.pdf) · [Proofs and counterexamples](../paper/radial-proofs.pdf) · [Original chat and material inventory](materials.md)
