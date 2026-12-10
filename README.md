# Radial Spaces Learning

A finite radial language model for Python next-token prediction. The checkpoint, byte-level tokenizer, count tables and CPU inference service are included. Train or serve from the repository root.

```sh
python -m pip install -r requirements.txt
python -m radial.runtime 'from collections import ' --seed 341
python -m uvicorn radial.api:app --host 127.0.0.1 --port 8178
```

On 352,178 held-out CPython positions the radial model reached 28.14 perplexity with 274,117 parameters. The matched flat head reached 24.91 with 451,237 parameters. A CPU restore reproduced the radial test loss. [GPU measurements](evidence/gpu.json) · [CPU replay](evidence/cpu-replay.json) · [Study protocol](research/protocol.md)
