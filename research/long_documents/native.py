"""Index each complete PDF once, allowing no access to the annotated pages."""

import sys
from base64 import b64encode
from time import perf_counter
from collections import Counter
import numpy as np
import torch

from equisymbol.document_eye import runtime, library, routes, shelf, postings
from research.document_eye import package
from research.document_eye.study import s
from research.reading_shelf import study as v
from . import study as d
from .study import b, c

STAGE = "native"
DOCS = "native.gz"
FIXED = (
    d.R / "reserve.py",
    d.path("reservation"),
    d.S / "routes.py",
    d.S / "index.py",
    d.S / "library.py",
    d.S / "observe.py",
    d.S / "volume_store.py",
    d.S / "shelf.py",
    d.S / "paths.cpp",
    d.S / "paths.py",
    d.S / "postings.cpp",
    d.S / "postings.py",
    d.S / "embedding.py",
    b.path("fit"),
    v.z.path("package"),
    "evidence/stream-v1/ordered-postings/books.json",
    "evidence/stream-v1/ordered-postings/photos.json",
)


def prepare(eye, entry, folder):
    group = entry["group"]
    name = f"{folder}/volume-{group:03d}.eqbook"
    begin = perf_counter()
    volume = library.Volume.open(eye, d.document(entry), cache=d.W / name)
    ready = perf_counter()
    assert (
        volume.directory["source_sha256"] == entry["sha"]
        and len(volume.identities) == entry["count"]
    )
    finder = routes.Finder(shelf.Shelf([("book", volume)]))
    rows = []
    for q in entry["questions"]:
        start = perf_counter()
        obj = eye.question(q["text"])
        assert obj.key == q["ink"]
        results, used = finder.optical(obj.view.marks)
        assert set(results) == set(routes.NATIVE)
        clocks = dict(took=perf_counter() - start, **used)
        rows.append(
            dict(
                row=q["row"],
                ink=q["ink"],
                cost=clocks,
                marks=c.digest(obj.view.marks.tobytes()),
                signal=b64encode(obj.view.marks.astype("<f4").tobytes()).decode(
                    "ascii"
                ),
                scores={
                    k: [float(z) if np.isfinite(z) else None for z in results[k]]
                    for k in routes.NATIVE
                },
            )
        )
    return dict(
        group=group,
        name=name,
        sha=entry["sha"],
        images=list(volume.identities),
        time=ready - begin,
        metadata=volume.directory,
        bytes=volume.index.nbytes,
        sites=int(volume.index.sizes.sum()),
        answers=rows,
    )


def main(pin, fit_pin, posting_pin):
    tick, bound = d.begin(
        STAGE, d.R / "native.py", *FIXED, *package.contract(), gpu=True
    )
    postings_pin = c.sha("evidence/stream-v1/ordered-postings/books.json")
    assert postings_pin == posting_pin
    postings.verify_release()
    fit = b.read("fit", fit_pin)
    package_info = v.z.read("package", fit["package"])
    stamp = package_info["files"][runtime.NAME]
    group = d.read("reservation", pin)
    roster = d.roster(group)
    assert not group["failed"] and all(x["count"] >= 1 for x in roster)
    stored = "indexes"
    folder = d.W / stored
    folder.mkdir(mode=0o700, exist_ok=True)
    assert not folder.is_symlink() and not folder.stat().st_mode & 0o077
    torch.set_float32_matmul_precision("highest")
    begin = s.energy()
    clock = perf_counter()
    eye = runtime.Reader.load(pin=stamp, device="cuda")
    torch.cuda.synchronize()
    ready = perf_counter()
    details = []
    for entry in roster:
        report = prepare(eye, entry, stored)
        details.append(report)
        print(
            len(details), entry["count"], round(perf_counter() - ready, 2), flush=True
        )
    measured = s.measure(begin)
    # The directory's internal digest covers the payload. Our release hash
    # covers the entire file, including its embedded digest.
    pinset = {v["name"]: c.sha(d.W / v["name"]) for v in details}
    pinset[DOCS] = c.rows(d.W / DOCS, details)
    assert d.rows(dict(files=pinset), DOCS) == details
    cache = Counter(
        "restored" if r["metadata"]["restored"] else "created" for r in details
    )
    d.publish(
        STAGE,
        tick,
        bound,
        files=pinset,
        store=dict(cache),
        reader=stamp,
        fit=fit_pin,
        posting_pin=posting_pin,
        reservation=pin,
        load_s=ready - clock,
        measured=measured,
        requests=group["requests"],
        pages=group["pages"],
        index_s=sum(r["time"] for r in details),
        query_s=sum(q["cost"]["took"] for r in details for q in r["answers"]),
        packed_bytes=sum((d.W / r["name"]).stat().st_size for r in details),
        clipped=sum(r["metadata"]["clipped"] for r in details),
        sites=sum(r["sites"] for r in details),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
