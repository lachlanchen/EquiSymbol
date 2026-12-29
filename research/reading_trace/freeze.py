"""Freeze address predictions and original RGB evidence before using answer keys."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.tokens import lexicon
from equisymbol.document_eye import runtime
from equisymbol.document_eye.alignment import Evidence
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from research.document_eye import raw
from research.reading_glance import grade
from research.reading_glance.study import c, e, z
from . import study as t
from .study import g


def packet(album, stem, folio):
    if not len(folio):
        return dict(cuts=[], files={})
    rgb, cuts = print_run.proof(folio)
    assets = {
        "marks.eqg": Carrier.make(lexicon(), folio).payload,
        "marks.png": png(rgb),
    }
    files = {}
    for key, payload in assets.items():
        album.writestr(ZipInfo(stem + key), payload)
        files[key] = c.digest(payload)
    return dict(cuts=[list(c) for c in cuts], files=files)


def receive(album, stem, delivered):
    payload = album.read(stem + "written.eqg")
    assert c.digest(payload) == delivered["files"]["written.eqg"]
    view = Carrier.receive(lexicon(), payload)
    assert not view.corrections
    return view.characters


def check_packet(album, stem, record, original):
    keys = record["files"]
    if not len(original):
        assert not keys and not record["cuts"]
        return 0
    assert set(keys) == {"marks.png", "marks.eqg"}
    values = {k: album.read(stem + k) for k in keys}
    assert all(c.digest(values[k]) == v for k, v in keys.items())
    runtime.verify(values["marks.eqg"], values["marks.png"], record["cuts"], original)
    return len(original)


def collect(ledger, units, compact, native, labels, replies, out):
    with e.archive(compact, e.BANK) as bank, e.archive(compact, e.SCORES) as post:
        for i, (row, unit) in enumerate(zip(ledger, units, strict=True)):
            rec, h = e.load(bank, i)
            scores, k = e.load(post, i)
            assert h == native[i]["bank"] and k == native[i]["scores"]
            e.check_shape(unit, rec)
            start = perf_counter()
            optical = Evidence(rec["mark"], labels)
            first = perf_counter() - start
            tape = e.restore(rec)
            weights = {
                key: scores[e.key_of("predict", key)][:, 0]
                for key in ("normal", "other_q")
            }
            weights["uniform"] = np.ones(len(tape))
            traces = {}
            ranks = {}
            forms = {}
            for writer in t.WRITERS:
                incoming = row["arms"][writer]
                stem = f"{i}/{writer}/"
                letters = receive(replies, stem, incoming)
                forms[writer] = (
                    grade.old.normalize("".join(letters))
                    if incoming["answer"]["valid"] and None not in letters
                    else ""
                )
                items = {}
                for way in t.WAYS:
                    start = perf_counter()
                    trace = optical.match(
                        letters, weights[way], complete=incoming["answer"]["valid"]
                    )
                    elapsed = perf_counter() - start
                    if way == "normal":
                        ranks[writer] = trace.rank()
                    original = Folio(
                        tuple(Glyph.from_image(im) for im in tape.stream(trace.sites))
                    )
                    saved = packet(out, stem + way + "/", original)
                    items[way] = dict(
                        **trace.record(),
                        **saved,
                        seconds=elapsed,
                        rectangles=rec["frames"][list(trace.sites)].tolist(),
                    )
                traces[writer] = items
            chosen = "guided" if ranks["guided"] > ranks["wide"] else "wide"
            yield dict(
                index=i,
                source=row["source"],
                question=row["question"],
                bank=h,
                scores=k,
                chosen=chosen,
                setting=first,
                writers=traces,
                same=bool(forms["wide"] and forms["guided"] == forms["wide"]),
            )
            if (i + 1) % 32 == 0:
                print(i + 1, "pages", flush=True)


def replay(rows, src, units, native, album):
    count = Counter()
    names = set()
    with ZipFile(z.file(src, "sample.zip")) as photos:
        for i, (r, u) in enumerate(zip(rows, units, strict=True)):
            assert r["index"] == i and r["question"] == u["ink"]
            assert r["source"] == u["sha"] and r["bank"] == native[i]["bank"]
            data = photos.read(u["sha"])
            assert c.digest(data) == u["sha"]
            original = raw.decode(data)
            count["pages"] += 1
            for key in t.WRITERS:
                for way in t.WAYS:
                    a = r["writers"][key][way]
                    assert len(a["sites"]) == len(a["rectangles"])
                    assert len(a["sites"]) + len(a["missing"]) == len(a["offsets"])
                    marks = Folio(
                        tuple(
                            Glyph.from_image(original.crop(tuple(frame)))
                            for frame in a["rectangles"]
                        )
                    )
                    stem = f"{i}/{key}/{way}/"
                    names.update(stem + k for k in a["files"])
                    count["marks"] += check_packet(album, stem, a, marks)
                    count["strips"] += int(bool(a["sites"]))
                    count["responses"] += 1
    assert len(album.namelist()) == len(names) and set(album.namelist()) == names
    assert count["pages"] == 256 and count["responses"] == 1536
    return dict(count)


def main(pin, package_pin):
    tick, b = t.start("freeze", t.R / "freeze.py")
    seal, ledger, src, units = grade.originals(pin)
    _, compact, _, native = g.enrollment(seal["guide"])
    package = z.read("package", package_pin)
    labels = c.read(z.W / runtime.NAME, package["files"][runtime.NAME])["labels"]
    results = []

    def write(f):
        with ZipFile(f, "w") as out, ZipFile(g.private(seal, g.INK)) as replies:
            results.extend(
                collect(ledger, units, compact, native, labels, replies, out)
            )

    assets = {
        t.INK: c.install(t.W / t.INK, write),
        t.ROWS: c.rows(t.W / t.ROWS, results),
    }
    rows = list(c.consume(t.W / t.ROWS, assets[t.ROWS]))
    with ZipFile(c.check(t.W / t.INK, assets[t.INK])) as album:
        verified = replay(rows, src, units, native, album)
    stats = {}
    for writer in t.WRITERS:
        elapsed = np.asarray(
            [r["setting"] + r["writers"][writer]["normal"]["seconds"] for r in rows]
        )
        stats[writer] = dict(
            total=elapsed.sum().item(),
            median=float(np.median(elapsed)),
            p95=float(np.percentile(elapsed, 95)),
        )
    t.publish(
        "freeze",
        tick,
        b,
        files=assets,
        verified=verified,
        glance=pin,
        guide=seal["guide"],
        package=package_pin,
        alignment_seconds=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
