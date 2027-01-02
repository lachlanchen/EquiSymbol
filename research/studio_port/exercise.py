"""Ordinary calls inside the isolated test environment, with no reference access."""

from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json
import os
import sys

sys.path.insert(0, "/model")


def main():
    from PIL import Image
    import torch
    from radial.ilm.tokens import vocabulary
    from equisymbol.studio_ink import desk, server, strip
    from equisymbol.paired_stream import PairedStrip
    from equisymbol.letter_parts.port import show_pair

    assert not os.path.exists("/model/.git") and not os.path.exists("/model/data")
    import socket

    assert [n for _, n in socket.if_nameindex()] == ["lo"]
    assert Path.home() == Path("/home/reader")
    assert not any(Path("/home").glob("*/ProjectsLFS"))
    assert not any(Path("/model/.local").rglob("*.jsonl*"))
    assert len(list(Path("/model/.local/stream-v1").rglob("*.safetensors"))) == 7
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()

    def source(i):
        return Path("/sample", str(i)).read_bytes()

    def h(o):
        return sha256(o.eqr).hexdigest() if o else None

    def pack(d):
        if d is None:
            return None
        p = PairedStrip.loads(d.eqr)
        assert len(p) == d.record["count"]
        return dict(sha=h(d), cells=len(p))

    saved = {}

    def call(key, p, op, q=None, **kw):
        t = perf_counter()
        r = unit.submit(p, op, q, **kw)
        torch.cuda.synchronize()
        s = r.report
        a = {
            "seconds": perf_counter() - t,
            "source": pack(r.source),
            "question": pack(r.question),
            "reply": pack(r.reply),
            "citation": pack(getattr(r, "citation", None)),
            "bounds": s.get("bounds"),
            "status": s.get("status"),
        }
        if op == "answer":
            x = s["writing"]
            a.update(
                stop=x["stop"],
                steps=[u["action"] for u in x["steps"]],
                matches=x["matches"],
            )
            if r.reply:
                seq = PairedStrip.loads(r.source.eqr)
                exact = PairedStrip.loads(r.citation.eqr)
                assert seq.select(*s["bounds"]) == exact
                assert exact.reading == PairedStrip.loads(r.reply.eqr).reading
            else:
                assert s["status"] == "declined"
        if op == "translate":
            assert s["translation"]["complete"]
        saved[key] = a
        return r

    t = perf_counter()
    with desk.session() as unit:
        torch.cuda.synchronize()
        load = perf_counter() - t
        page = "The riverside pool opens on 18 June. The indoor pool will reopen on 30 July."
        ask = "When will the indoor pool reopen?"
        base = call("notice0", page, "answer", ask)
        call("ids", vocabulary().encode(page), "answer", vocabulary().encode(ask))
        call("paired", base.source.eqr, "answer", base.question.eqr)
        call("missing", source(0), "answer", source(1))
        tr = call("translation", source(2), "translate")
        assert h(call("reread", tr.reply.eqr, "read").reply) == h(tr.reply)
        call("return", page, "answer", ask)
        tour = call(
            "columns",
            server.EXAMPLE,
            "answer",
            "Where does the afternoon tour start?",
            layout="columns",
        )
        assert h(tour.reply) == h(call("reused", tour.reply.eqr, "read").source)
        for opt in ("rows", "strokes"):
            call(opt, server.EXAMPLE, "read", layout=opt)
        with Image.open("/sample/3") as p, Image.open("/sample/4") as q:
            call("de-0", p.copy(), "answer", q.copy(), layout="letters")
        cue = "What is the seal at the north gate?"
        call(
            "drawn",
            "The seal at the north gate is 𓁺. The seal at the south gate is 𒀸.",
            "answer",
            cue,
            temporary=True,
        )
        original = source(5)
        description = show_pair(original, "drawings", None).text
        marks = PairedStrip.loads(original).reading.cells
        shapes = [
            a.original()
            for c, a in zip(description, marks, strict=True)
            if c == "\ufffc"
        ]
        assert len(shapes) == 2
        for i, pair in enumerate([shapes, shapes[::-1]]):
            input_packet = strip.with_drawings(
                "The seal at the north gate is {1}. The seal at the south gate is {2}.",
                pair,
            )
            call("historical" + str(i), input_packet, "answer", cue, temporary=True)
        assert unit.base.tasks.current == "reader"
        # Verify the local static resources can be served from this installation.
        import urllib.request

        with server.foreground(unit) as local:
            for path in ("/", "/studio.js", "/studio.css", "/tour.png"):
                with urllib.request.urlopen(local.url + path, timeout=10) as doc:
                    assert doc.status == 200 and doc.read()
        board = {
            "gpu": torch.cuda.get_device_name(),
            "peak": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
        }
    assert board["peak"] < 16 << 30
    print(
        json.dumps(
            dict(load_s=load, calls=saved, board=board, interfaces=["lo"], static=4),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
