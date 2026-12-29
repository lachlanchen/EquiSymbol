"""One warm reading per observed question. Persist the original visual streams first."""

from collections import Counter
from itertools import groupby
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import torch
from research.quote_or_silence import emit as orig
from research.visual_evidence import pictures
from . import study as s, fit
from .study import c, q, model

RUNS = {"full": 23030, "time": 256}


def names(label):
    return label + ".jsonl.gz", label + ".zip"


def files():
    return [
        s.R / "write.py",
        s.R / "fit.py",
        s.path("fit"),
        q.HERE / "emit.py",
        q.HERE / "seal.py",
        c.check(q.OUT / "seal.json", s.OLD),
        "research/visual_evidence/pictures.py",
        "research/emit_stream_glance.py",
        "research/stream_exam_kit.py",
        "radial/stream_folio.py",
        "equisymbol/visible_reply.py",
        "research/visual_reading/reserve.py",
    ]


def source_dev(bound):
    book = pictures.verify(bound["bindings"]["old"]["views"])
    data = pictures.eligibility(book["population"])
    images = orig.load_rows(pictures.BASE / "sources.gz", book["files"]["sources.gz"])
    grouped = {}
    for r, row in zip(pictures.inputs(data), images, strict=True):
        assert r["id"] == row["id"] and c.digest(r["passage"]) == row["page"]["passage"]
        k = (r["language"], r["passage"])
        grouped.setdefault(k, []).append((r, row["page"]["views"]))
    assert book["summary"]["pages"] == len(grouped)
    with ZipFile(pictures.BASE / "pages.zip") as z:
        for (lang, p), part in grouped.items():
            views = part[0][1]
            assert all(v == views for _, v in part)
            for name in pictures.VIEWS:
                raw = z.read(views[name])
                assert c.digest(raw) == views[name]
                yield "dev", lang, name, p, raw, [r for r, _ in part]


def documents(bound, src):
    yield from source_dev(bound)
    rows = orig.load_rows(q.PRIVATE / "transfer.gz", src["files"]["transfer.gz"])
    printer = q.Lines()
    for p, batch in groupby(rows, key=lambda x: x["passage"]):
        requests = list(batch)
        raw = q.encode(printer.print(p)[0], "clean")
        h = c.digest(raw)
        assert all(r["pixels"] == h for r in requests)
        yield "transfer", "zh", "clean", p, raw, requests


def requests(label):
    bound, src = s.previous()
    panel = orig.panel(src)
    keys = {p["id"] for p in panel}
    found = {}
    for kind, lang, v, p, raw, block in documents(bound, src):
        for r in block:
            if label == "time" and (v != "clean" or r["id"] not in keys):
                continue
            entry = (
                orig.identity(kind, lang, v, p, c.digest(raw), r),
                raw,
                r["question"],
            )
            if label == "full":
                yield entry
            else:
                assert r["id"] not in found
                found[r["id"]] = entry
    if label == "time":
        for item in panel:
            entry = found.pop(item["id"])
            assert (
                entry[0]["passage"] == item["page"]
                and entry[0]["language"] == item["language"]
            )
            yield entry
        assert not found


def load(pin, label):
    doc = s.read("fit", pin)
    for k in doc["files"]:
        s.file(doc, k)
    v = c.read(s.file(doc, s.PIN))
    assert (
        v["reader"] == q.READER
        and v["method"] == s.PROTOCOL
        and v["cuts"] == doc["cuts"]
    )
    if label == "time":
        reader = model.Reader.load(
            sha256=doc["files"][s.PIN], device="cuda", capture=True
        )
        return reader.model, dict(paired=reader.cuts)
    native = model.old.System.load(
        model.old.DEEP, q.READER, device="cuda", capture=False
    )
    heads = {
        k: model.restore(s.file(doc, fit.weight(k)), v["weights"][k], "cuda")
        for k in s.ARMS
    }
    native.attention = model.Pass(native, heads, capture=True)
    return native, {k: v["cuts"][k] for k in s.ARMS}


@torch.inference_mode()
def read(net, settings, raw, ask):
    net.attention.latest = None
    try:
        view = net.observe(ask, raw)
    except (ArithmeticError, ValueError) as err:
        return dict(failure="camera/" + type(err).__name__, detected=None), None
    if view.head is None:
        return dict(failure="width", detected=len(view.field)), None
    proposal = view.answer(net.attention)
    vectors = net.attention.take()
    assert set(vectors) == set(settings)
    decisions = {k: model.release(v, settings[k]) for k, v in vectors.items()}
    rendered = proposal.spelling()
    streams = dict(
        original=orig.serialize(proposal.evidence),
        working=orig.serialize(proposal.visual),
    )
    return dict(
        failure=None,
        detected=len(view.field),
        left=proposal.left,
        right=proposal.right,
        boxes=proposal.boxes,
        spelling=rendered.text,
        holes=list(rendered.holes),
        confidence=proposal.probability,
        logits=vectors,
        decision=decisions,
    ), streams


def timed(net, settings, raw, ask):
    torch.cuda.synchronize()
    t = perf_counter()
    result, streams = read(net, settings, raw, ask)
    torch.cuda.synchronize()
    result["elapsed"] = perf_counter() - t
    return result, streams


def issue(label, pin):
    t = perf_counter()
    net, cuts = load(pin, label)
    torch.cuda.synchronize()
    setup = perf_counter() - t
    r = next(q.project.rows("train", c.read(q.sources.OUT, q.base.POP)))
    raw = q.encode(
        q.sources.printing.Print(r["language"]).print(r["passage"])[0], "clean"
    )
    warm, _ = timed(net, cuts, raw, r["question"])
    assert not warm["failure"]
    table, archive = names(label)
    rows = []
    seen = set()
    counts = Counter()

    def store(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for info, picture, question in requests(label):
                out, streams = timed(net, cuts, picture, question)
                orig.packet("compact", z, seen, picture, out, streams)
                rows.append(dict(info, **out))
                counts["/".join(info[k] for k in ("kind", "language", "view"))] += 1
                if out["failure"]:
                    counts["failures"] += 1
                if len(rows) % 1024 == 0:
                    print(label, len(rows), round(perf_counter() - t, 1), flush=True)
        assert len(rows) == RUNS[label]

    package = c.install(s.W / archive, store)
    state = dict(
        n=len(rows),
        setup=setup,
        warmup=warm["elapsed"],
        read_s=sum(r["elapsed"] for r in rows),
        files=len(seen),
        counts=counts,
    )
    print(label, state, flush=True)
    return state, {archive: package, table: c.rows(s.W / table, rows)}


def main(pin):
    t, b = s.begin("write", *files(), gpu=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = s.energy.energy()
    report = {}
    store = {}
    for label in RUNS:
        report[label], batch = issue(label, pin)
        store.update(batch)
        torch.cuda.empty_cache()
    s.end("write", t, b, gpu=start, fit=pin, runs=report, files=store)


if __name__ == "__main__":
    main(*sys.argv[1:])
