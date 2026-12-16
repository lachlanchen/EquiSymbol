"""Run the same finite portability cases in a checkout and an isolated installation."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter

from equisymbol.continuation import History
from equisymbol.feedback import readback
from equisymbol.stream import decode


def signature(x):
    return sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def history(h):
    return dict(
        decisions=len(h.events),
        events=signature(h.events),
        cells=len(h.visual),
        ink=h.visual.fingerprint,
        files={k: sha256(v).hexdigest() for k, v in h.files().items()},
    )


def probe(pipe, folder, *, exact_only=False, edit=False):
    q = json.loads((folder / "q.json").read_bytes())
    start = perf_counter()
    forms = [q["typed"], decode("tokens", json.dumps(q["tokens"])), decode("ink", folder / "q.html")]
    projections = [pipe.prepare(form).working.visual.fingerprint for form in forms]
    assert len(set(projections)) == 1
    seen = dict(question=projections[0])
    generated = {}
    times = {"views": perf_counter() - start}

    def write(name, question, source=None, prefix=None, anonymous=False):
        t = perf_counter()
        before = History() if prefix is None else prefix
        model = pipe.write(
            question, source, history=before, maximum=64 - len(before.events), pictures_only=anonymous
        )
        times[name] = perf_counter() - t
        reply = model.reply
        assert reply.trace["prior"] == len(before.events)
        trace = reply.trace
        h = History.from_reply(reply)
        assert len(h.visual) == len(model.citations)
        stamps = [(x["verb"], x.get("begin"), x.get("end")) for x in trace["events"]]
        row = dict(
            visual=history(h),
            stop=reply.stop,
            operation=signature(stamps),
            source=signature([c.record() for c in model.citations]),
        )
        if anonymous:
            assert not any(x is not None for x in reply.projection.cells) and "reading" not in trace
        else:
            spelling = model.spelling()
            row.update(spelling=signature(spelling.cells), tokens=signature(spelling.tokens()))
            if not exact_only:
                row.update(optical=signature([readback(reply, minimum=p) for p in (0, 0.8)]))
            else:
                assert "reading" not in trace
        generated[name] = row
        return h

    initial = write("typed", forms[0])
    if edit:
        idx = initial.events.index("stamp")
        keep = initial.through(idx + 1)
        pos = len(keep.visual) - 1
        if "equisymbol.radial" in sys.modules:
            from equisymbol.radial.stream_written_page import square, read_bytes
        else:
            from radial.stream_written_page import square, read_bytes
        original = read_bytes(keep.visual.cells[pos])
        altered = keep.replace(pos, square(bytes(255 - v for v in original)))
        assert altered.visual != keep.visual and altered.events == keep.events
        seen["changed"] = history(altered)
        write("edited", forms[2], prefix=altered, anonymous=True)
    for name, question in zip(("tokens", "ink"), forms[1:], strict=True):
        write(name, question, anonymous=True)
        assert generated[name] == {
            k: generated["typed"][k] for k in ("visual", "stop", "operation", "source")
        }
    photo = pipe.prepare(decode("image", folder / "print.png"))
    mark = pipe.prepare(decode("mark", folder / "mark.png"))
    assert len(mark) == 1 and len(photo) > 0
    seen["photograph"] = dict(ink=photo.working.visual.fingerprint, cells=len(photo))
    seen["shape"] = mark.working.visual.fingerprint
    write("illustrated", photo, mark)
    return dict(views=seen, replies=generated, elapsed=times, rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


def installed(folder):
    import torch
    import equisymbol
    from equisymbol.writer import load

    torch.set_num_threads(1)
    root = Path(folder)
    package = Path(equisymbol.__file__).resolve().parent.parent
    assert package == Path.cwd() / "package"
    args = json.loads((root / "launch.json").read_bytes())

    def restore(project):
        start = perf_counter()
        pipe = load(args["file"], args["pin"], projection=args["projection"] if project else None)
        return pipe, perf_counter() - start

    with_read, opening = restore(True)
    assert with_read.writer.mode == args["head"]
    normal = probe(with_read, root, edit=args["edit"])
    result = dict(projected=normal, load=opening, n=with_read.writer.parameters)
    del with_read
    if args["head"] != "address":
        no_read, clock = restore(False)
        strict = probe(no_read, root, edit=args["edit"], exact_only=True)
        assert "readout" not in vars(no_read.writer)
        result.update(unassisted=strict, exact_load=clock)
    else:
        try:
            restore(False)
        except ValueError as exc:
            assert "projection" in str(exc)
        else:
            raise AssertionError("The Address control needs a projection")
    roots = set()
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("radial", "research"):
            raise AssertionError("Checkout imports in an installed inference")
        if name.split(".")[0] == "equisymbol" and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            assert path.is_relative_to(package)
            roots.add(str(path.relative_to(package)))
    result["modules"] = sorted(roots)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    installed(sys.argv[1])
