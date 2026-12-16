"""Isolated installed-package probe. Run from delivery.py, never import the research tree."""

from hashlib import sha256
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import json
import os
import sys
from time import perf_counter


def digest(data):
    return sha256(data).hexdigest()


def sign(data):
    return digest(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def get(f):
    return json.loads(Path(f).read_bytes())


def guard(config):
    tree = Path(config["checkout"])
    allowed = config["file"]
    wd = Path.cwd()
    assert tree.is_absolute() and tree not in wd.parents
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    for name in sys.path:
        assert not Path(name).resolve().is_relative_to(tree)

    def check(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise AssertionError("Unexpected service dependency")
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = os.path.abspath(os.fsdecode(args[0]))
            if target.startswith(str(tree) + os.sep) and target != allowed:
                raise AssertionError("Unexpected project read", target)

    sys.addaudithook(check)


def proof(package):
    assert not ({"radial", "research"} & sys.modules.keys())
    for name, mod in list(sys.modules.items()):
        if name == "equisymbol" or name.startswith("equisymbol."):
            path = getattr(mod, "__file__", None)
            if path is not None:
                assert Path(path).resolve().is_relative_to(package)
    return sum(k.startswith("equisymbol.") for k in sys.modules)


def record(out):
    from equisymbol.draft import History

    a = out.reply
    h = History.from_reply(a)
    assert a.trace["readback"] == "none" and "reading" not in a.trace
    return dict(
        pixels=h.visual.fingerprint,
        stop=a.stop,
        operations=sign(a.trace["events"]),
        steps=len(h.events),
        boundaries=sign(h.boundaries),
        cells=len(h.visual),
    )


def attempt(pipe, folder, question):
    from equisymbol.draft import Draft

    observed = pipe(question, maximum=32, pictures_only=True)
    first = Draft.from_response(observed)
    raw = first.png()
    assert Draft.load(raw) == first
    (folder / "first.png").write_bytes(raw)
    keep = min(4, len(first.history.events))
    prefix = first.through(keep)
    again = pipe.resume(prefix.png(), maximum=16, pictures_only=True)
    full = Draft.from_response(again, previous=prefix.history)
    assert full.through(keep) == prefix
    suffix = full.png()
    assert Draft.load(suffix) == full
    (folder / "resumed.png").write_bytes(suffix)
    return dict(
        question=first.question.fingerprint,
        initial=record(observed),
        kept=keep,
        suffix=record(again),
        draft=digest(raw),
        continued=digest(suffix),
    )


def inputs(pipe, folder):
    from equisymbol.stream import decode
    from equisymbol.draft import Draft

    prompt = get("q.json")
    query = prompt["typed"]
    ids = decode("tokens", json.dumps(prompt["tokens"]))
    ink = decode("ink", Path("q.html"))
    page = decode("image", Path("print.png"))
    mark = decode("mark", Path("mark.png"))
    seen = []
    for value in (query, ids, ink):
        r = pipe(value, maximum=32, pictures_only=True)
        seen.append(dict(input=r.question.working.visual.fingerprint, reply=record(r)))
    assert seen[0] == seen[1] == seen[2]
    p, m = (pipe.prepare(x).working.visual for x in (page, mark))
    assert len(p) > 0 and len(m) == 1
    mixed = pipe(query, mark, source=page, maximum=32, pictures_only=True)
    blob = Draft.from_response(mixed).png()
    d = Draft.load(blob)
    assert d.question.cells == ink.strip_labels().cells + m.strip_labels().cells
    assert d.source == p.strip_labels()
    (folder / "mixed.png").write_bytes(blob)
    return dict(
        typed_ids_page=seen[0],
        photograph=dict(cells=len(p), pixels=p.fingerprint),
        single=m.fingerprint,
        mixed=record(mixed),
        draft=digest(blob),
    )


def state(w):
    from equisymbol.tune import _identity

    moments = {}
    for name, p in w.trainable.items():
        for key, tensor in w.opt.state[p].items():
            t = tensor.detach().contiguous().numpy()
            moments[key + "." + name] = (str(t.dtype), list(t.shape), digest(t.tobytes()))
    assert any(n.startswith("exp_avg_sq.") for n in moments)
    return dict(
        writer=_identity(w.writer.model),
        predictor=_identity(w.head),
        moments=sign(moments),
        count=len(moments),
    )


def train(pipe, folder):
    import torch
    from equisymbol.draft import Draft, Folio, Glyph, History
    from equisymbol.model import Model
    from equisymbol.tune import _identity
    from equisymbol.radial.stream_written_page import square, read_bytes

    base = pipe.writer.writer.model
    initial = _identity(base)
    lessons = []
    drafts = []
    for k, r in enumerate(get("plan.json")):
        raw = Path("page%d.png" % k).read_bytes()
        assert digest(raw) == r["sha256"]
        drafts.append(Draft.load(raw))
        lessons.append(pipe.lesson(raw, start=r["start"]))
    assert len(lessons) == 10 and len({lesson.start for lesson in lessons}) >= 2
    assert any(
        lesson.start == 1
        and any(isinstance(x, Glyph) and max(x.width, x.height) > 0 for x in lesson.answer.visual.cells)
        for lesson in lessons
    )
    w = pipe.workshop(scope="decoder", rate=1e-4, forecast=0.5, horizon=1)
    assert w.teacher is base

    def external(mark):
        try:
            return read_bytes(mark) not in w.loss.index
        except ValueError:
            return True

    # Both positions in an intervention must be outside the bank. The first
    # is visible as feedback and the second must be a supported copy.
    extensions = [
        lesson
        for lesson in lessons
        if lesson.start == 1
        and len(lesson.answer.visual) == 2
        and all(external(g) for g in lesson.answer.visual.cells)
    ]
    assert len(extensions) == 2
    # Use all byte values exactly once for the unsupported stamp.
    outside = History(Folio((square(bytes(range(256))),)), ("stamp",))
    try:
        w.objective([pipe.lesson(Draft(drafts[0].question, None, outside).png())])
    except ValueError as exc:
        assert "outside the pen" in str(exc)
    else:
        raise AssertionError("An unsupported target was silently fitted")

    @torch.no_grad()
    def measure(workshop):
        return [float(workshop.objective([lesson]).nll.item()) for lesson in lessons]

    cost0 = measure(w)
    step1 = w.step(lessons)
    saved = folder / "step-one"
    cursor = w.save(saved)
    assert digest((saved / "manifest.json").read_bytes()) == cursor
    checkpoint = state(w)
    step2 = w.step(lessons)
    costs = measure(w)
    end = state(w)
    again = pipe.workshop(resume=saved, manifest_sha256=cursor)
    assert state(again) == checkpoint and again.step(lessons) == step2
    assert state(again) == end and measure(again) == costs and len(w.trainable) == len(again.trainable)
    for k, v in w.trainable.items():
        assert torch.equal(v, again.trainable[k])
    assert _identity(base) == initial and end["writer"] != initial
    dest = folder / "export"
    exported = again.save(dest)
    assert digest((dest / "manifest.json").read_bytes()) == exported
    model = Model.load(
        dest / "writer.safetensors", get(dest / "manifest.json")["files"]["writer.safetensors"]
    )
    assert _identity(model.writer.writer.model) == end["writer"]
    first = drafts[0]
    produced = model(first.question, source=first.source, maximum=32, pictures_only=True)
    for engine in (w, again):
        with torch.inference_mode():
            response = engine.writer.write(
                lessons[0].page, maximum=32, width=4096, cache=True, full=False
            )
        assert response.cells.strip_labels().fingerprint == produced.reply.visual.fingerprint
        assert (
            response.trace() == produced.reply.trace["events"] and response.stop == produced.reply.stop
        )
    new = Draft.from_response(produced).png()
    (folder / "exported.png").write_bytes(new)
    return dict(
        initial=initial,
        checkpoint=checkpoint,
        final=end,
        losses=[step1, step2],
        export=exported,
        first=record(produced),
        exported=digest(new),
        updated=w.parameters,
        predictor=sum(p.numel() for p in w.head.parameters()),
        improved=sum(c < b for c, b in zip(costs, cost0, strict=True)),
        individual=[dict(before=old, after=new) for old, new in zip(cost0, costs, strict=True)],
        unregistered_copies=len(extensions),
        rejected_unavailable_stamp=True,
    )


def main():
    config = get("run.json")
    guard(config)
    import torch
    import equisymbol
    from equisymbol.model import Model
    from equisymbol.stream import decode

    torch.set_num_threads(1)
    package = Path.cwd() / "package"
    assert Path(equisymbol.__file__).resolve().parent.parent == package
    start = perf_counter()
    m = Model.load(config["file"], config["pin"])
    restored = perf_counter() - start
    inventory = m.inventory()
    assert inventory["writer"] == config["writer"] and not inventory["projection_supplied"]
    report = dict(inventory=inventory, restore=restored)
    folder = Path(config["arm"])
    folder.mkdir()
    cases = []
    for i in range(config["pages"]):
        frame = folder / str(i)
        frame.mkdir()
        cases.append(attempt(m, frame, decode("ink", Path("input%d.html" % i))))
    report["cases"] = cases
    if config["exercise"]:
        report["views"] = inputs(m, folder)
        report["correction"] = train(m, folder)
    report.update(loaded=proof(package), peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
