"""Send ordinary requests to one isolated installation, without expected replies."""

from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from time import perf_counter

sys.path.insert(0, "/model")


def main():
    from PIL import Image
    import torch
    from equisymbol.glyph_studio import session
    from equisymbol.paired_stream import PairedStrip

    assert Path.home() == Path("/home/reader")
    interfaces = [n for _, n in socket.if_nameindex()]
    assert interfaces == ["lo"]
    assert all(
        not Path(p).exists() for p in ("/model/.git", "/model/data", "/model/evidence")
    )
    assert not any(Path("/model/.local").rglob("*.jsonl*"))
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
    records = {}

    def pack(doc, provided=None):
        if doc is None:
            return None
        # Keep the actual packet for every comparison with an outside digest.
        # For the input file also check independent re-encoding of its photographs.
        raw = doc.eqr
        assert doc.record["eqr_sha256"] == sha256(raw).hexdigest()
        opened = PairedStrip.loads(raw)
        assert len(opened) == doc.record["count"]
        newer = opened.eqr
        again = PairedStrip.loads(newer)
        assert again == opened
        if newer != raw:
            from radial.stream_exchange import HEADER
            from equisymbol.paired_stream import parts

            assert provided is not None and raw == provided
            src, read = parts(raw)
            second, read_again = parts(newer)
            size = HEADER.size + HEADER.unpack_from(src)[-2]
            assert src[:size] == second[:size] and read == read_again
            assert all(
                (u.width, u.height, u.rgba) == (v.width, v.height, v.rgba)
                for u, v in zip(
                    opened.original.cells, again.original.cells, strict=True
                )
            )
        return dict(
            sha=sha256(raw).hexdigest(),
            cells=len(opened),
            repacked=sha256(newer).hexdigest(),
        )

    def submit(label, page, task="read", question=None, layout="rows"):
        t = perf_counter()
        result = app.submit(page, task, question, layout=layout)
        torch.cuda.synchronize()
        seconds = perf_counter() - t
        assert label not in records
        data = result.report
        word = data.get("writing") or {}
        records[label] = dict(
            seconds=seconds,
            mode=task,
            layout=layout,
            status=data.get("status"),
            source=pack(result.source, page if isinstance(page, bytes) else None),
            question=pack(result.question),
            answer=pack(result.reply),
            citation=pack(getattr(result, "citation", None)),
            bounds=data.get("bounds"),
            stop=word.get("stop"),
            index=word.get("index"),
            candidates=data.get("candidates"),
        )
        if task == "answer" and result.reply is not None:
            part = PairedStrip.loads(result.source.eqr).select(*data["bounds"])
            assert part.eqr == result.citation.eqr
            assert part.reading == PairedStrip.loads(result.reply.eqr).reading
        return result

    def sample(i):
        return Path("/sample") / str(i)

    def page(i):
        with Image.open(sample(i)) as src:
            return src.copy()

    inputs = json.loads(sample(7).read_bytes())
    assert set(inputs) == {"paragraph", "question", "art", "compute"}
    t = perf_counter()
    with session() as app:
        torch.cuda.synchronize()
        load = perf_counter() - t
        first = submit("first", inputs["paragraph"], "answer", inputs["question"])
        for j, lang in enumerate(["en", "zh"]):
            layout = "artlatin" if lang == "en" else "arthan"
            for i in range(2):
                src = page(2 * j + i)
                name = lang + "-" + str(i)
                raw = submit(name, src, layout=layout)
                for k, question in enumerate(inputs["art"][lang]):
                    key = name + "-" + str(k)
                    r = submit(
                        key, raw.source.eqr if i else src, "answer", question, layout
                    )
                    assert r.source.eqr == raw.source.eqr
                    if r.reply is not None:
                        assert r.citation.eqr == r.reply.eqr
                        if i == 0 and k == 0:
                            r2 = submit(key + "-reopen", r.reply.eqr)
                            assert r.reply.eqr == r2.source.eqr
            for operation in ("number", "work"):
                count = submit(
                    operation + "-" + lang, inputs["compute"][lang], operation
                )
                if count.reply is not None:
                    check = submit(operation + "-" + lang + "-reopen", count.reply.eqr)
                    assert count.reply.eqr == check.source.eqr
        vi = submit("spaces", page(5), "answer", page(6), "spaces")
        translated = submit("translate", sample(4).read_bytes(), "translate")
        assert translated.report["translation"]["complete"]
        back = submit("again", translated.reply.eqr)
        assert back.source.eqr == translated.reply.eqr
        final = submit("last", first.source.eqr, "answer", first.question.eqr)
        assert first.reply.eqr == final.reply.eqr
        assert app.app.base.tasks.current == "reader"
        gpu = dict(
            model=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        assert gpu["peak"] < 18 << 30
    print(
        json.dumps(
            dict(
                interfaces=interfaces,
                load_s=load,
                board=gpu,
                calls=records,
                spacing=dict(
                    source=vi.source.text,
                    question=vi.question.text,
                    answer=vi.reply.text if vi.reply else None,
                ),
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
