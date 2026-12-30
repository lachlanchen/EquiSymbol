"""One invocation in a checkout with no shared data directories."""

from __future__ import annotations
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


def bytes_hash(raw):
    return sha256(raw).hexdigest()


def represent(obj):
    return bytes_hash(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    )


def state(model):
    import torch
    import numpy as np

    core = model.system
    table = core.attention.lexicon
    layers = dict(
        network=core.attention.scorer,
        camera=core.eye,
        projection=core.projector,
        optical=core.language.writer.writer.camera,
    )
    seen = set()
    count = {}
    values = {}

    def check(name, t):
        if isinstance(t, torch.Tensor):
            t = t.detach().cpu().numpy()
        a = np.ascontiguousarray(t)
        assert not a.dtype.hasobject and name not in values
        values[name] = [str(a.dtype), list(a.shape), bytes_hash(a.tobytes())]

    for name, net in layers.items():
        assert not net.training
        count[name] = 0
        for p in net.parameters():
            assert not p.requires_grad and p.data_ptr() not in seen
            count[name] += p.numel()
            seen.add(p.data_ptr())
        for key, v in net.state_dict().items():
            check(name + "." + key, v)
    for key in ("keys", "values", "rank", "embeddings", "empty"):
        check(key, getattr(core, key))
    for key in ("observations", "keys", "slots", "labels"):
        check("space." + key, getattr(core.space, key))
    check("cache", core.cache.rows)
    check("nodes", table.nodes)
    check("scores", table.scores)
    return dict(
        count=count,
        parameters=sum(count.values()),
        values=values,
        gap=model.gap.fingerprint,
        words=[w.fingerprint for w in model.words],
        shapes=represent(core.shapes),
        register=represent([g.digest for g in core.register]),
    )


def unknown(model):
    from radial.stream_folio import Folio, Glyph
    from radial.ilm.tokens import lexicon
    from equisymbol.visible_reply import Carrier

    word = Folio.typed("river", lexicon().alphabet.spelling.tiles).strip_labels()
    raw = bytes(
        c
        for y in range(19)
        for x in range(17)
        for c in ((19, 3, 85, 255) if (x + 2 * y) % 9 <= 2 else (235, 240, 241, 255))
    )
    field = Folio((*word.cells[:2], Glyph(17, 19, raw), *word.cells[2:]))
    payload = Carrier.make(lexicon(), field)
    assert [i for i, _ in payload.unidentified] == [2] and not payload.corrections
    session = model.open(field)
    assert session.page.n == 6
    original = session.page.field.stream(0, 6)
    assert original == field and original.cells[2].rgba == raw
    output = session.ask("What?")
    assert output.observation.original.stream(2, 3).cells[0].rgba == raw
    return dict(
        source=field.fingerprint,
        unknown=2,
        packet=bytes_hash(payload.payload),
        original=original.fingerprint,
        reply=output.output.visible.fingerprint,
    )


def reading(app, net, network, sequence):
    page, questions = sequence
    first = perf_counter()
    answers = []
    try:
        book = app.Book(net, network, page)
    except ValueError as exc:
        msg = {"error": str(exc), "scope": "page"}
        return [msg] * len(questions), perf_counter() - first
    for question in questions:
        try:
            out = book.ask(question)
        except ValueError as exc:
            answers.append(dict(error=str(exc), scope="question"))
            book.reset()
            continue
        record = dict(out.record)
        assert record.pop("read_seconds") >= 0
        if record.get("support") is not None:
            record["support"] = dict(record["support"])
            assert record["support"].pop("seconds") >= 0
        data = {k: bytes_hash(v) for k, v in out.files.items()}
        assert record["answer"]["packet"] == data["answer.eqg"]
        answers.append(
            dict(
                record=represent(record),
                files=data,
                action=record["action"],
                previous=bool(record["previous"]),
            )
        )
    return answers, perf_counter() - first


def distribution():
    import importlib.metadata

    root = Path.cwd()
    programs = set()
    packages = set()
    mapped = set()
    for item in list(sys.modules.values()):
        location = getattr(item, "__file__", None)
        if not location:
            continue
        p = Path(location).resolve()
        if not p.is_file():
            continue
        if p.is_relative_to(root):
            programs.add(str(p.relative_to(root)))
        elif "site-packages" in p.parts:
            packages.add(p.parts[p.parts.index("site-packages") + 1].split(".")[0])
        else:
            continue
        mapped.add(p)
    deps = {
        d: importlib.metadata.version(d)
        for d in ("torch", "numpy", "Pillow", "safetensors", "msgpack")
    }
    return dict(
        code=sorted(programs),
        code_bytes=sum(Path(v).stat().st_size for v in programs),
        packages=sorted(packages),
        versions=deps,
        python=sys.version.split()[0],
        seen_bytes=sum(p.stat().st_size for p in mapped),
    )


def main(t0, network, backend, pin, reader, full):
    import msgpack
    import torch

    user = Path.home()
    assert user.is_relative_to(Path.cwd())
    assert not torch.cuda.is_initialized()
    assert len(os.sched_getaffinity(0)) == torch.get_num_threads() == 1
    from equisymbol import follow_page as app, direct_reader

    assert app.RELEASES[network] == reader
    request = msgpack.unpackb(sys.stdin.buffer.read(), raw=False)
    assert request and len(request[0][1]) == 1
    ready = perf_counter()
    if backend == "direct":
        path = Path("evidence/stream-v1/direct-reader") / (network + ".json")
        model = direct_reader.load(path, pin=pin, reader=reader)
    else:
        assert backend == "original"
        model = app.inherited(network)
    begin = perf_counter()
    first, seconds = reading(app, model, network, request[0])
    end = perf_counter()
    assert len(first) == 1 and "error" not in first[0]
    answer = dict(
        first=first[0],
        loaded=begin - ready,
        total=end - t0,
        first_seconds=seconds,
        first_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if full == "all":
        answer["tensors"] = state(model)
        answer["unknown"] = unknown(model)
        observations = [reading(app, model, network, r) for r in request[1:]]
        answer["signals"] = [row for seq, t in observations for row in seq]
        answer["seconds"] = [t for seq, t in observations]
        answer["software"] = distribution()
    else:
        assert full == "first" and len(request) == 1
    assert not torch.cuda.is_initialized()
    wrong = [
        k
        for k, m in list(sys.modules.items())
        if k.split(".")[0] in ("radial", "research", "equisymbol")
        and getattr(m, "__file__", None)
        and not Path(m.__file__).resolve().is_relative_to(Path.cwd())
    ]
    assert not wrong
    print(json.dumps(answer, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main(float(sys.argv[1]), *sys.argv[2:])
