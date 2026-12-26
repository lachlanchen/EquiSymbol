"""Run as a customer of the sparse public model, with just the assigned inputs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import torch

from equisymbol import language, passage


def measure(model, page, question=None, *, name=None, layout="proportional"):
    start = perf_counter()
    a = passage.read(model, page, question, layout=layout)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    r = a.report
    if name is not None:
        a.save(name)
        assert all(
            sha256((name / k).read_bytes()).hexdigest() == v
            for k, v in r["files"].items()
        )
    assert language.see(a.eqg).glyphs == a.glyphs
    return dict(
        stop=a.stop,
        answer=r["text"],
        size=len(a.glyphs),
        packet=r["files"]["answer.eqg"],
        marks=r["files"]["decisions.eqg"],
        steps=len(r["feedback"]),
        source=r["sheet"],
        shown=r["shown"],
        positions=r["positions"],
        layout_read=r["layout"],
        seconds=seconds,
    )


def main(rows, destination):
    target = Path(destination)
    target.mkdir(mode=0o700)
    start = perf_counter()
    with language.open_model() as model:
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.cuda.synchronize()
        ready = perf_counter()
        assert not model.about["shelf"]
        examples = {}
        prompt = "初一，河桥图书馆在东门还书，西门领证。初二，两个窗口交换了位置。"
        q = "初二在哪里还书？"
        for label, src, question in (
            ("first", prompt, "初一在哪里还书？"),
            ("second", prompt, q),
            ("photo", target / "second/sheet.png", None),
            ("stream", target / "second/source/sheet", None),
            ("question", prompt, target / "second/source/question/glyphs.eqg"),
        ):
            examples[label] = measure(model, src, question, name=target / label)
        i = 0
        tick = perf_counter()
        with Path(rows).open() as source, (target / "records.jsonl").open("x") as dest:
            for line in source:
                item = json.loads(line)
                for j, x in enumerate(item["prompts"]):
                    for layout in ("fixed_cells", "proportional"):
                        sample = (target / layout) if i < 2 else None
                        out = measure(
                            model,
                            item["passage"],
                            x["question"],
                            layout=layout,
                            name=sample,
                        )
                        out.update(article=item["article"], question=j, layout=layout)
                        print(
                            json.dumps(out, ensure_ascii=False), file=dest, flush=True
                        )
                        i += 1
                if i % 64 == 0:
                    print(
                        i,
                        "of 768 readings",
                        round(perf_counter() - tick, 2),
                        flush=True,
                    )
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        work = perf_counter() - tick
    files = {}
    for name, m in tuple(sys.modules.items()):
        if name.split(".")[0] not in (
            "equisymbol",
            "radial",
            "research",
        ) or not getattr(m, "__file__", None):
            continue
        p = Path(m.__file__).resolve().relative_to(Path.cwd().resolve())
        files[str(p)] = sha256(p.read_bytes()).hexdigest()
    result = dict(
        load_s=ready - start,
        examples=examples,
        count=i,
        calls_s=work,
        peak=peak,
        reserved=reserved,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=len(os.sched_getaffinity(0)),
        project=files,
    )
    (target / "run.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
