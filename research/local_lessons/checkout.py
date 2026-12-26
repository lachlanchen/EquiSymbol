"""Check the public lesson files without any private data or GPU allocation."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from research.sightline import checkout
from research.visual_dialogue import common as c

# Last code commit for the sparse checkout. No dependency on study outputs.
BASE = "98b241aa3825bbbfc47d07a1b2843576a6d58fce"
HERE = Path("ilm-lessons-files.txt")
PROBE = r"""
from pathlib import Path
import json
import torch
from equisymbol import learn_pages as lp
assert Path(lp.__file__).resolve().parent.parent == Path.cwd()
assert not torch.cuda.is_initialized()
p = Path("lessons.jsonl")
p.write_text('{"question":"What does 木 mean?","answer":"tree"}\n', encoding="utf8")
src, marks = lp.inspect(p)
row, = lp.read_rows(src, marks)
codes = lp.answer_codes(row["answer"])
q = lp.language.see(row["question"])
q.save(Path("question"))
assert q == lp.language.Source.open(Path("question"))
state = lp.State.initial()
dest = Path("fixture")
meta = lp.write(dest,state,dict(completed=False))
pin = lp.digest(lp.encoded(meta))
reloaded, _ = lp.restore(dest,pin)
assert state.identity == reloaded.identity
(dest / "adam.safetensors").unlink()
v, _ = lp.restore(dest,pin,training=False)
assert torch.equal(v,state.vectors) and not torch.cuda.is_initialized()
print(json.dumps(dict(state=state.identity, weights=meta["files"]["weights.safetensors"],
                      scalars=v.numel(), codes=len(codes), loaded_without_adam=True)))
"""


def main():
    rev, small = checkout.VERSION, checkout.SMALL
    try:
        checkout.VERSION = BASE
        checkout.SMALL = HERE
        root = Path(".local/stream-v1")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with TemporaryDirectory(dir=root) as tmp:
            package = checkout.copy_to(Path(tmp))
            setup = checkout.run(tmp, "equisymbol.setup_sightline")
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT")
            }
            env.update(
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1",
            )

            def run(*args):
                return subprocess.check_output(
                    [sys.executable, *args], env=env, cwd=tmp, text=True
                )

            for command, flag in [("train", "--recover"), ("ask", "--pin")]:
                assert flag in run("-m", "equisymbol.learn_pages", command, "--help")
            test = json.loads(run("-c", PROBE))
            assert test["scalars"] == 81920
            print(
                json.dumps(
                    dict(
                        revision=BASE,
                        listing=c.sha(HERE),
                        installed=package["count"],
                        bytes=package["size"],
                        setup=setup["result"],
                        verifier=c.sha(Path(__file__)),
                        helper=c.sha(Path("research/sightline/checkout.py")),
                        fixture=test,
                        training=False,
                        model_answer=False,
                    ),
                    indent=2,
                )
            )
    finally:
        checkout.VERSION, checkout.SMALL = rev, small


if __name__ == "__main__":
    main()
