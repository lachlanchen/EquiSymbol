# Reproduction

Run commands from the root after installing `research/requirements.txt`. A CUDA build of PyTorch is required for fitting. The CPU inference path uses the same weights. Supply exactly one visible GPU for each training command. Execute the study commands serially.

```sh
python -m pip install -r research/requirements.txt
python tools/fetch_data.py
CUDA_VISIBLE_DEVICES=0 python -m radial.train .local/Python-3.12.8.tar.xz --out .local/refit
PYTHONPATH=. python tools/replay.py .local/Python-3.12.8.tar.xz
CUDA_VISIBLE_DEVICES=0 python -m research.sweep .local/Python-3.12.8.tar.xz .local/wiki
CUDA_VISIBLE_DEVICES=0 python -m research.scale .local/wiki
python -m research.verify_router
python -m research.transfer .local/go1.23.4.src.tar.gz .local/wiki
python -m research.summarize
```

The two study drivers resume from completed per-arm ledgers. To rerun from scratch, move `evidence/sweep` and `evidence/scale` to a new backup directory in a disposable checkout. The training script writes its run ledger under `evidence` even when a different weight directory is requested. A wall-clock budget changes the update count on different hardware. The public checkpoint records a separate training run with cosine learning-rate decay.

To repeat the historical integrity audit, download the [original release ZIP](https://github.com/lachlanchen/RadialSpacesLearning/releases/tag/source-archive-2026-12-08) and run `python tools/audit_archive.py Yuniverse_Radial_ILM_All_Versions.zip`. The archive contains historical data formats and its own original scripts. Current inference loads safetensors, JSON, and fixed-type NumPy tables.

**Serving.** Start a single Uvicorn worker on a loopback address. `GET /healthz` returns the loaded weight digest. `POST /v1/next-token` accepts `prompt` and `k`. `POST /v1/completions` accepts `prompt`, `seed` and `max_new_tokens`. Completion also returns token IDs, the truncation count and whether generation reached EOF or the limit. Prompts are bounded at 16,384 UTF-8 bytes, conditioning uses the most recent 96 tokens and the output limit is 128 tokens. One request runs per worker; a busy worker responds with HTTP 429. Text may contain replacement characters when sampled pieces form invalid UTF-8. Applications can use the returned token IDs for exact attribution.

```sh
curl -s http://127.0.0.1:8178/healthz
curl -s http://127.0.0.1:8178/v1/next-token -H 'Content-Type: application/json' -d '{"prompt":"from collections import ","k":5}'
```

The [systemd template](../deploy/radial-spaces.service.in) gives the local deployment configuration. Set `@PROJECT@` to the checkout and `@PYTHON@` to its interpreter. The shipped service binds to loopback and its numerical validation covers one host. Multi-user internet service, reliability under sustained load, semantic correctness of generated programs, and production traffic SLOs have separate requirements.
