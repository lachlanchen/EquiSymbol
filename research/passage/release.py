"""Materialise the standalone installation without copying a model checkpoint."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.sightline import checkout
from research.train_stream_corpus import energy
from research.page_budget.study import electricity
from . import study as s
from .study import c
from research.novel_pages import study as n


def main(pin, prior):
    t = s.begin("release", True)
    reserve = n.read("reserve", pin)
    assert n.read("recount", prior)["passed"]
    items = checkout.list_files(s.L.read_text())
    client = s.R / "client.py"
    files = n.bind(
        *items,
        s.R / "__init__.py",
        s.R / "study.py",
        s.R / "release.py",
        client,
        s.A / "protocol.md",
        n.path("reserve"),
        n.path("recount"),
        "research/train_stream_corpus.py",
        "research/sightline/checkout.py",
        "research/page_budget/study.py",
    )
    assert not s.DEST.exists()
    with TemporaryDirectory(dir=s.W) as temp:
        d = Path(temp).resolve()
        inputs = d / "questions"
        with inputs.open("x") as fd:
            for i, p in enumerate(
                c.consume(n.QUESTIONS, reserve["files"]["questions"])
            ):
                assert i == p["article"]
                print(
                    json.dumps(
                        dict(
                            article=i,
                            passage=p["passage"],
                            prompts=[
                                dict(question=b["question"]) for b in p["prompts"]
                            ],
                        ),
                        ensure_ascii=False,
                    ),
                    file=fd,
                )
        assert i + 1 == 192
        root = d / "checkout"
        for p in items:
            dst = root / p
            dst.parent.mkdir(exist_ok=True, parents=True)
            os.link(p, dst)
        assert not (root / ".local").exists()
        tick = perf_counter()
        assert (
            checkout.run(root, "equisymbol.setup_sightline")["result"]["alphabet"]
            == "linked"
        )
        setup = perf_counter() - tick
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("EQUISYMBOL_ILM_ROOT", "PYTHONPATH")
        }
        env.update(
            TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
        )
        a = energy([0])
        tick = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                client.read_text(),
                str(inputs),
                str(s.DEST.resolve()),
            ],
            env=env,
            check=True,
            cwd=root,
        )
        wall = perf_counter() - tick
        b = energy([0])
        result = json.loads((s.DEST / "run.json").read_bytes())
        assert result["threads"] == 1 and result["count"] == 768
        assert all(
            files[name] == digest and Path(name) in items
            for name, digest in result["project"].items()
        )
    archive = {
        f.relative_to(s.DEST).as_posix(): c.sha(f)
        for f in s.DEST.rglob("*")
        if f.is_file()
    }
    s.publish(
        "release",
        t,
        files,
        prior=prior,
        reserve=pin,
        files=archive,
        setup_s=setup,
        process_s=wall,
        samples=[a, b],
        joules=electricity(a, b),
        package=dict(files=len(items), bytes=sum(f.stat().st_size for f in items)),
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
