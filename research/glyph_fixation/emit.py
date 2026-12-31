"""Use the optical pointer on both volumes and on each chosen edition."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile
import cv2
import torch
from equisymbol.document_eye import history as m, plate_index as scan
from research.book_history import emit as old, directory
from . import study as s
from .study import c, h


def questions():
    raw = h.read("review", s.PRIOR["review"])
    rows = list(c.consume(h.W / "test.gz", raw["files"]["test.gz"]))
    # The prediction driver needs no target, reference subject or block labels.
    return [{k: v[k] for k in ("text", "edition", "print", "damage")} for v in rows]


def main(pin):
    t, b = s.start(
        "emit",
        s.file("fit"),
        s.R / "emit.py",
        h.path("directory"),
        h.path("review"),
        h.R / "directory.py",
        h.R / "emit.py",
        h.S / "plate_index.py",
        h.V / "point_and_read.py",
        h.V / "shape_names.py",
        "equisymbol/visible_reply.py",
        "radial/stream_exchange.py",
        "radial/ilm/tokens.py",
    )
    fit = s.read("fit", pin)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    d, index = directory.get(s.PRIOR["directory"])
    alphabet = scan.names.Alphabet.load(h.file(d, directory.ALPHABET))
    books = {k: h.ed.book(k) for k in h.BOOKS}
    camera = scan.camera()
    prompts = questions()
    assert len(prompts) == 960
    packets = {}
    ledger = []
    times = {}
    routes = Counter()

    def generate(out):
        with ZipFile(out, "w") as stream:
            for name in s.NEW:
                weights = fit["models"][name]
                reader = m.Pointer(
                    m.Focus.load(weights["path"], weights["state"]), alphabet
                )
                elapsed = Counter()
                checked = Counter()
                for i, item in enumerate(prompts):
                    now = perf_counter()
                    call = old.solve(reader, item, index)
                    elapsed.update(
                        locate=perf_counter() - now,
                        question=call.pop("look_s"),
                        rank=call.pop("ranking_s"),
                    )
                    response = call["question"]
                    if item["print"] == "standard" and checked[item["edition"]] < 5:
                        for key, obj in old.channels(item["text"]):
                            assert reader.read(obj) == response
                            routes[key] += 1
                        checked[item["edition"]] += 1
                    for choice in call["selections"].values():
                        top = choice["answer"]
                        if not top:
                            continue
                        address = top["edition"] + "/" + str(top["page"])
                        if address not in packets:
                            now = perf_counter()
                            _, page = index.issue(camera, books, response, choice)
                            elapsed.update(render=perf_counter() - now)
                            for k, v in page.files.items():
                                stream.writestr(address + "/" + k, v)
                            packets[address] = {
                                k: page.record[k] for k in ("boxes", "sha256")
                            }
                        choice["packet"] = address
                    ledger.append(dict(i=i, name=name, **call))
                    if i % 240 == 239:
                        print(name, i + 1, len(packets), flush=True)
                assert set(checked) == set(h.BOOKS)
                times[name] = dict(elapsed)

    c.install(s.MEDIA, generate)
    assert len(ledger) == 1920 and len(routes) == 5 and set(routes.values()) == {20}
    s.end(
        "emit",
        t,
        b,
        fit=pin,
        calls=len(ledger),
        queries=len(prompts),
        transport=dict(routes),
        seconds=times,
        streams=c.sha(s.MEDIA),
        records=c.rows(s.ROWS, ledger),
        packets=c.rows(
            s.PACKETS, [dict(address=k, record=v) for k, v in packets.items()]
        ),
        count=len(packets),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
