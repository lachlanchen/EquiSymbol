"""Read the held part of the official training collection with Page before fitting anything."""

from __future__ import annotations
from collections import Counter, defaultdict
import sys
from time import perf_counter
import torch

from equisymbol import ink_confidence as model, scan_pixels as px
from equisymbol.scan import Sheet
from equisymbol.field_system import View
from research.document_reading import projection as p, align, witness
from research.page_memory import documents as d, release
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import study as s, reserve

DATA = s.LOCAL / "readings.gz"
MARKS = s.LOCAL / "readings.zip"


def read_documents(net, roster, pictures):
    groups = defaultdict(list)
    for request in roster:
        groups[request["page"]].append(request)
    n = 0
    for (r, words, error), (key, document, source, digest) in zip(
        align.stored(), p.training(), strict=True
    ):
        assert (key, document, digest) == (r["page"], r["document"], r["encoded"])
        if key not in groups:
            continue
        assert r["fold"] == "diagnostic"
        ink = px.picture(source)
        assert r["pixels"] == px.fingerprint(ink) and list(ink.shape) == r["size"]
        sheet = (
            Sheet.image(ink, words)
            if error is None
            else Sheet(ink, None, None, failure="overflow")
        )
        view = net.route(source)
        signal = None
        if view.camera == "scan":
            view = View("scan", sheet, view.logit)
            if not sheet.failure:
                signal = model.Signals.open(sheet.page, sheet.words)
        for q in groups.pop(key):
            assert (q["order"], q["encoded"], q["pixels"]) == (
                r["index"],
                digest,
                r["pixels"],
            )
            assert s.c.digest(q["question"]) == q["query"] and q["document"] == document
            reply = net.read_view(q["question"], view)
            frozen = d.record(reply, pictures)
            yield dict(
                id=q["id"],
                page=key,
                document=document,
                output=frozen,
                features=model.measure(frozen, signal),
            )
        n += 1
        if n % 50 == 0:
            print("pages", n, flush=True)
    assert not groups


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "observe",
        s.path("reserve"),
        s.CODE,
        release.OUT,
        d.SOURCES[0],
        "research/page_memory/release.py",
        "equisymbol/scan.py",
        "equisymbol/whole_page.py",
        "equisymbol/scan_vision.py",
        "equisymbol/scan_plane.py",
        "equisymbol/field_system.py",
        "research/document_reading/witness.py",
        "research/stream_runtime.py",
        gpu=True,
    )
    r = s.read("reserve", pin)
    assert r["qualified"]
    roster = list(s.rows(r, reserve.DATA))
    pack = release.verify(s.RELEASE)
    assert pack["models"]["page"]["sha256"] == s.PAGE
    align.verify(s.OPTICAL)
    with job(0.75) as run:
        assert run.world == 1
        before = energy(run.gpus)
        net = release.restore(pack, "page", run.device, capture=True)
        torch.cuda.synchronize()
        start = perf_counter()
        with witness.Store(MARKS, True) as pictures:
            items = list(read_documents(net, roster, pictures))
        torch.cuda.synchronize()
        secs = perf_counter() - start
        after = energy(run.gpus)
        peak = torch.cuda.max_memory_allocated()
        assert peak < 21 << 30 and "4090" in torch.cuda.get_device_name()
    assert len(items) == r["population"]["questions"]
    assert [x["id"] for x in items] == [x["id"] for x in roster]
    s.c.rows(DATA, items)
    eligible = [i for i in items if i["features"] is not None]
    docs = len({i["document"] for i in eligible})
    s.end(
        "observe",
        t,
        b,
        [DATA, MARKS],
        reserve=pin,
        reader=s.PAGE,
        eligible=len(eligible),
        documents=docs,
        qualified=len(eligible) >= 256 and docs >= 32,
        camera=dict(Counter(i["output"]["camera"] for i in items)),
        peak_gpu=peak,
        reader_s=secs,
        whole_board=[before, after],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
