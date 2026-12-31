"""Worker for the measured installation. Contains no answer key or training data."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from importlib.metadata import version


def digest(data):
    return hashlib.sha256(data).hexdigest()


def retained(engine):
    import torch

    core = engine.system._camera
    modules = dict(
        answer=engine.model,
        lines=core.eye,
        # These are distinct objects derived from the frozen camera. Report
        # their resident cost separately from independently fitted arrays.
        folded_body=core.bands.body,
        folded_location=core.bands.locate,
        projection=core.projector,
        glyphs=core.language.writer.writer.camera,
    )
    registries = {"parameters": {}, "buffers": {}}
    all_params = set()
    seen = set()
    traces = {}
    for label, module in modules.items():
        assert isinstance(module, torch.nn.Module) and not module.training
        for kind, listing in [
            ("parameters", module.named_parameters()),
            ("buffers", module.named_buffers()),
        ]:
            cells = physical = 0
            for name, x in listing:
                if kind == "parameters":
                    all_params.add(id(x))
                if not x.numel():
                    continue
                assert x.device.type == "cpu" and (
                    x.is_contiguous()
                    or (
                        x.ndim == 4
                        and x.is_contiguous(memory_format=torch.channels_last)
                    )
                )
                identity = x.untyped_storage().data_ptr()
                address = (identity, x.storage_offset(), x.numel(), str(x.dtype))
                if address in seen:
                    continue
                assert not any(j[0] == identity for j in seen)
                seen.add(address)
                cells += x.numel()
                physical += x.numel() * x.element_size()
                traces[label + "." + kind + "." + name] = [
                    list(x.shape),
                    str(x.dtype),
                    digest(x.detach().reshape(-1).view(torch.uint8).numpy().tobytes()),
                ]
            registries[kind][label] = dict(elements=cells, bytes=physical)
    assert core.bands.bytes == sum(
        registries["parameters"][name]["bytes"]
        for name in ["folded_body", "folded_location"]
    )
    gc.collect()
    alive = {id(z) for z in gc.get_objects() if issubclass(type(z), torch.nn.Parameter)}
    if alive != all_params:
        from collections import Counter

        other = alive - all_params
        parents = Counter()
        for x in gc.get_objects():
            if not issubclass(type(x), torch.nn.Module) or not hasattr(x, "_modules"):
                continue
            if any(id(v) in other for v in x.parameters()):
                parents[(str(type(x)), sum(v.numel() for v in x.parameters()))] += 1
        raise ArithmeticError(
            (len(other), len(all_params - alive), str(parents)[-2000:])
        )
    return dict(
        **registries,
        total=sum(z["elements"] for z in registries["parameters"].values()),
        parameter_objects=len(alive),
        digest=digest(json.dumps(traces, sort_keys=True).encode()),
    )


def run(root, private, training, parent):
    assert sys.flags.isolated and sys.flags.dont_write_bytecode
    assert not any(Path(d).resolve() == training for d in sys.path)
    accessed = set()
    blocked = []

    def observe(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
            blocked.append(event)
            raise RuntimeError("Unexpected network use")
        if event == "subprocess.Popen":
            for a in args[1]:
                if str(a).endswith(".cpp"):
                    source = Path(a).resolve()
                    assert source.is_relative_to(root)
                    accessed.add(str(source.relative_to(root)))
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).absolute()
        if p.is_relative_to(root):
            if p.suffix in (".py", ".cpp"):
                accessed.add(str(p.relative_to(root)))
        elif not p.is_relative_to(private) and (
            p.is_relative_to(training) or p.is_relative_to(parent)
        ):
            blocked.append(str(p))
            raise RuntimeError(f"Unexpected checkout access {p}")

    sys.addaudithook(observe)
    import runpy

    entry = runpy.run_path(str(root / "__main__.py"))
    entry["prepare"](root)
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized() and os.getenv("CUDA_VISIBLE_DEVICES") == "-1"
    from equisymbol import linked_question as links
    from equisymbol.day import linked_run as link
    from equisymbol.day.questions import assemble
    from equisymbol.glyphs import _input

    def facts(r):
        if r is None:
            return None
        return dict(
            page=digest(r.strips["page"].eqg),
            query=digest(r.strips["question"].eqg),
            action=r.record["action"],
            packet=digest(r.answer.eqg) if r.answer else None,
            png=digest(r.answer.png) if r.answer else None,
        )

    rows = {}
    r = link.Reader()
    groups = json.loads(Path("pages.json").read_bytes())
    for key, t in groups.items():

        def supply(k):
            return Path(t[k]) if "-print-" in key else t[k]

        start = time.perf_counter()
        first = r.ask(supply("front"), supply("prompt"))
        took = time.perf_counter() - start
        second = r.follow(supply("next"), first, before=t["pre"], after=t["post"])
        rows[key] = dict(
            first=facts(first),
            second=facts(second),
            wall=time.perf_counter() - start,
            first_seconds=took,
            insert=second and second.record["insert"],
        )
        if first.answer and "-print-" in key:
            Path(key + ".eqg").write_bytes(first.answer.eqg)

    raw = Path("form.eqg").read_bytes()
    msg = assemble(
        dict(mode="insert", before="比较", after="的写法。", strip=_input(raw))
    )
    assert msg["strip"]["unidentified"] == len(links.marks(raw)) == 2
    v = r.desk.engine.engine
    weights = retained(v)
    assert not torch.cuda.is_initialized()
    known = set()
    for name, m in list(sys.modules.items()):
        if name.split(".")[0] in {"radial", "equisymbol", "research"}:
            loc = getattr(m, "__file__", None)
            if loc:
                p = Path(loc).resolve()
                assert p.is_relative_to(root), p
                known.add(str(p.relative_to(root)))
    code = sorted(known | accessed)
    assert set(known) <= set(accessed)
    assert not blocked, blocked
    info = {
        p: version(p)
        for p in [
            "torch",
            "numpy",
            "Pillow",
            "safetensors",
            "aiohttp",
            "orjson",
            "regex",
        ]
    }
    info["Python"] = sys.version.split()[0]
    report = dict(
        arrays=weights,
        rows=rows,
        forms=msg["strip"]["packet"],
        code=code,
        versions=info,
        blocked=blocked,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    Path("observed.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(*(Path(a).resolve() for a in sys.argv[1:]))
