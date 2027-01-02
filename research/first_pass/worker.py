"""One process for the cold first reply or for the tensor and application replay."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import json
import resource


def sign(t):
    import torch

    if not t.is_contiguous():
        raise ValueError("Non-contiguous stored weight")
    h = sha256()
    data = t.detach().view(torch.uint8).view(-1)
    for block in data.split(8 << 20):
        h.update(memoryview(block.cpu().numpy()))
    return dict(
        sha=h.hexdigest(), shape=list(t.shape), dtype=str(t.dtype), size=data.numel()
    )


def signature(engine):
    import torch

    current = engine.ready.app.app
    reader = current.base
    body = reader.standard.net
    assert reader.tasks.net is body is reader.writer.net is reader.larger.net.body
    buffers = dict(body.named_buffers())
    assert "cosine" in buffers and "sine" in buffers
    state = dict(("body/" + k, sign(t)) for k, t in body.named_parameters())
    state.update({"buffer/" + k: sign(t) for k, t in buffers.items()})
    state["extension"] = sign(reader.larger.net.rows)
    for kind, update in reader.tasks.deltas.items():
        state.update({kind + "/" + k: sign(t) for k, t in update.items()})

    def vocabulary(abc):
        h = sha256()
        for part in (abc.paths, abc.seeds, abc.prefix, abc.suffix, abc.lookup):
            h.update(json.dumps(part, separators=(",", ":")).encode())
        return h.hexdigest()

    assert not body.training and all(t.is_cuda for t in body.parameters())
    assert torch.cuda.is_initialized()
    return dict(
        shape=asdict(body.shape),
        extended=asdict(reader.larger.net.shape),
        tensors=state,
        standard=vocabulary(reader.standard.tape.abc),
        wide=vocabulary(reader.larger.tape.abc),
        table=reader.alphabet,
        task=reader.tasks.current,
        parameters=body.count(),
    )


def main(mode, task, root):
    t = perf_counter()
    from equisymbol.field_studio import batch, release
    from equisymbol.field_studio.__main__ import opened
    from equisymbol.glyph_studio import profile

    profile.enable()
    import torch

    if mode == "first":
        from equisymbol.first_pass.studio import factory
    else:
        assert mode == "stock"
        factory = None
    req = root / ("one.jsonl" if task == "cold" else "list.jsonl")
    all_rows = []
    digest = None
    opened_s = None
    with opened(factory=factory) as engine:

        def notify(reply):
            nonlocal digest, opened_s
            all_rows.append(reply)
            if "error" in reply:
                raise RuntimeError("The application rejected this request")
            n = len(all_rows)
            if task == "cold":
                assert n == 1 and reply["mode"] == "answer" and engine.ready.large
                torch.cuda.synchronize()
                print("SAVED", perf_counter(), flush=True)
            elif n <= 4:
                assert not engine.ready.large and not reply["loaded"]
                if n == 4:
                    assert digest is None
                    opened_s = engine.ready.open(True)
                    torch.cuda.synchronize()
                    digest = signature(engine)

        with req.open("rb") as stream:
            code = batch.run(
                stream, root, root / "answers", engine, release.ACTIVE, notify
            )
        assert code == 0 and len(all_rows) == (1 if task == "cold" else 24)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        assert peak < 16 << 30
    assert engine.ready.closed and engine.ready.app is None
    used = resource.getrusage(resource.RUSAGE_SELF)
    report = dict(
        mode=mode,
        task=task,
        rows=all_rows,
        opened_s=opened_s,
        state=digest,
        peak=peak,
        seconds=perf_counter() - t,
        rss_kib=used.ru_maxrss,
        cpu=used.ru_utime + used.ru_stime,
    )
    with (root / "observed.json").open("x") as output:
        json.dump(report, output, sort_keys=True, allow_nan=False)
    print("DONE", task, len(all_rows), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("mode", choices=["first", "stock"])
    args.add_argument("task", choices=["cold", "panel"])
    args.add_argument("root", type=Path)
    opt = args.parse_args()
    main(opt.mode, opt.task, opt.root.resolve())
