"""Generate private crop proposals from request photos, before any label join."""

from collections import Counter
import sys
from time import perf_counter
import zipfile
import torch
from equisymbol.empty_interval import Reader, decide
from equisymbol.ink_span import answer
from equisymbol.visual_dialogue import ink
from radial.ilm.tokens import lexicon
from research.ink_span import sheets, weights
from . import study as n
from .study import s, c, w


def photos(rows):
    for r in rows:
        for v in range(2):
            key = dict(id=r["id"], group=r["group"], print=v)
            try:
                page, marks = sheets.form(r["passage"], r["question"], s.STYLES[v])
            except (ValueError, IndexError, OSError):
                yield key | dict(source=None), None, None
                continue
            yield key | dict(source=ink.visual_hash(page)), page, marks


def book(split, meta):
    path = n.CAL if split == "calibration" else n.DEV
    rows = list(c.consume(path, meta["files"][path.name]))
    assert len(rows) == meta["counts"][split]["requests"]
    return rows


def policies(label):
    return (
        ("original",)
        if label == "original"
        else ("always", "confidence", "empty", "zero")
    )


def predict(net, page, methods, thresholds):
    if page is None:
        return (
            dict(status="unprintable"),
            {},
            dict.fromkeys(methods, "unprintable"),
            None,
        )
    a, scores = net.proposal(page)
    out = {}
    for k in methods:
        action = decide(a, scores, k, thresholds.get(k))
        if action.status == "empty":
            assert action.eqg is action.png is action.span is action.places is None
        else:
            assert action is a
        out[k] = action.status
    return a.record(), scores, out, a


def artifacts(k):
    return n.W / (k + ".jsonl.gz"), n.W / (k + ".zip")


def main(split, pin):
    assert split in ("calibration", "dev")
    key = "pictures" if split == "calibration" else "vision"
    paths = [
        s.S / x
        for x in ("answer.py", "eye.py", "camera.py", "interval.py", "context.py")
    ]
    paths.extend([s.R / y for y in ("weights.py", "alphabet.py", "sheets.py")])
    if split == "dev":
        paths.append(n.path("thresholds"))
    t, b = n.begin(
        key,
        *paths,
        n.path("fit"),
        n.path("course"),
        n.path("roster"),
        n.R / "write.py",
        "equisymbol/empty_interval.py",
        s.EYE,
        s.file("scan"),
        "equisymbol/visual_dialogue/ink.py",
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/reading_edition.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_exchange.py",
        "radial/stream_tape.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    b.update(s.fonts())
    calibration = split == "calibration"
    calibration_receipt = None if calibration else n.read("thresholds", pin)
    thresholds = {}
    if calibration:
        fit = pin
    else:
        assert calibration_receipt["qualified"]
        fit = calibration_receipt["fit"]
        thresholds = calibration_receipt["thresholds"]
    d = n.read("fit", fit)
    course = n.read("course", d["course"])
    meta = n.read("roster", course["roster"])
    assert course["scan"] == w.OPTICS
    base = w.read("whole", d["ancestor"])
    scan = s.load("scan", w.OPTICS)
    assert base["total"] == d["total"] == 85836590
    rows = book(split, meta)
    assert calibration or all(
        not {"absent", "sites", "overlap"}.intersection(r) for r in rows
    )
    ledger, storage = artifacts(key)
    assert not ledger.exists() and not storage.exists()
    seen = set()
    outputs = []
    runtime = {}
    lexicon()
    start = s.energy()
    with zipfile.ZipFile(storage, "x") as z:
        for k, path, m in (
            ("original", w.W / "whole.safetensors", base),
            ("new", n.W / "fit.safetensors", d),
        ):
            if calibration and k == "original":
                continue
            tick = perf_counter()
            model = answer.Model.restore(s.EYE, scan["state"], path, m["state"], "cuda")
            net = Reader(model)
            torch.cuda.synchronize()
            runtime[k] = dict(
                restore=perf_counter() - tick,
                count=0,
                seconds=0,
                state=m["state"],
                size=weights.footprint(model),
            )
            for identity, page, _ in photos(rows):
                torch.cuda.synchronize()
                then = perf_counter()
                methods = ("always",) if calibration else policies(k)
                raw, scores, actions, reply = predict(net, page, methods, thresholds)
                torch.cuda.synchronize()
                sec = perf_counter() - then
                if reply:
                    for x, data in (("eqg", reply.eqg), ("png", reply.png)):
                        if data is not None:
                            h = raw[x]
                            assert h == c.digest(data)
                            label = h + "." + x
                            if label not in seen:
                                z.writestr(zipfile.ZipInfo(label), data)
                                seen.add(label)
                outputs.append(
                    identity
                    | dict(
                        model=k, answer=raw, scores=scores, actions=actions, seconds=sec
                    )
                )
                runtime[k]["count"] += 1
                runtime[k]["seconds"] += sec
                if len(outputs) % 250 == 0:
                    print(
                        key,
                        k,
                        len(outputs),
                        round(perf_counter() - tick, 2),
                        flush=True,
                    )
            assert runtime[k]["count"] == 2 * len(rows)
            del net, model
            torch.cuda.empty_cache()
    done = Counter(row["answer"]["status"] for row in outputs)
    print("requests", len(rows), "calls", len(outputs), done, flush=True)
    n.emit(
        key,
        t,
        b,
        split=split,
        fit=fit,
        roster=course["roster"],
        policy=None if calibration else pin,
        thresholds=thresholds,
        requests=len(rows),
        proposals=len(outputs),
        runtime=runtime,
        status=done,
        ledger=c.rows(ledger, outputs),
        pixels=c.sha(storage),
        device=s.measure(start),
        annotations_joined=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
