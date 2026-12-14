"""Build disjoint print and illustrated material, keeping the answer projection private."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from radial.stream_folio import Glyph, png
from radial.stream_tei import edition, is_private
from research import prepare_stream_crop_transfer as last
from research import stream_gaiji as past
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha, EVIDENCE, ROOT
from research.stream_exam_kit import save_rows, load_rows

HERE = "research/prepare_stream_open_print.py"
STUDY = "a97a4df2c6086ca77de7e7165354ba9d470ee6a6b634c6621aea390bcb49a808"
OLD = "543c40ff9622356a30e9fba64ac0b41e8fa58333b344e377a9cb8d0cfbb59a0e"
PREVIOUS = "7a0ada32d5bedc947c7928e6aa81381a75849f52a1657ec97ae7cd8d5256dd71"
HOME = ROOT / "open-print"
PUB = EVIDENCE / "open-print"
ROSTER = PUB / "sources.json"
SEALED = HOME / "roster"
REFERENCE = SEALED / "reference.jsonl.gz"
PIXELS = SEALED / "images.zip"
FLOW = last.flow
FACES = tuple(
    FLOW.FONTS[0].with_name("Noto" + k + ".ttc")
    for k in ("SansCJK-Light", "SerifCJK-Medium", "SansCJK-Bold")
)


class Press(FLOW.Press):
    def __init__(self, index, pt):
        self.index, self.pt = index, pt
        file = FACES[index]
        with TTFont(file, fontNumber=2, lazy=True) as face:
            self.support = {k for k, v in face.getBestCmap().items() if face.getGlyphID(v)}
        self.font = ImageFont.truetype(str(file), pt, index=2, layout_engine=ImageFont.Layout.BASIC)
        self.step = lru_cache(maxsize=32768)(self.advance)


def inputs():
    assert __debug__ and sha(PUB / "protocol.md") == STUDY
    assert sha(past.SOURCES) == OLD and sha(last.materials.TEST) == PREVIOUS
    return dict(
        protocol=STUDY,
        documents=PREVIOUS,
        pages=OLD,
        fonts={p.name: sha(p) for p in FACES},
        code={
            s: sha(s)
            for s in (
                HERE,
                last.HERE,
                "research/stream_gaiji.py",
                "research/stream_inline_material.py",
                "research/prepare_stream_paper_questions.py",
                "research/prepare_stream_flow.py",
                "research/stream_flow_material.py",
                "radial/stream_tei.py",
                "radial/stream_folio.py",
            )
        },
    )


def text_pages(append):
    ids, bodies, previous = last.exclusion()
    existing = last.verify(PREVIOUS)
    old = read(last.materials.TEST)
    for r in load_rows(last.STORE, old["files"][last.STORE.name]):
        ids.add(r["identity"])
        bodies.add(r["body"])
    previous.update(k for s in existing for k in s["images"].values())
    presses = [Press(*args) for args in last.OPTIONS]
    result = {}
    for i, name in enumerate(FLOW.COLLECTIONS):
        c = Counter()
        source = FLOW.Corpus(name, "dev")
        for j in last.earlier.roster(494300 + i, source.count):
            c["visited"] += 1
            u, t = source.get(j, 480)
            key = last.earlier.body(t)
            if u in ids or key in bodies:
                c["old"] += 1
                continue
            if len(t) < 144:
                c["short"] += 1
                continue
            face = presses[(c["count"] + i) % len(presses)]
            seed = last.materials.seed(u)
            drawn = face.print(t, seed)
            if drawn is None:
                c["unavailable"] += 1
                continue
            gray, lines = drawn
            pictures = last.variant(gray, seed)
            h = set(map(past.digest, pictures))
            if len(h) != 2 or previous.intersection(h):
                c["seen"] += 1
                continue
            ids.add(u)
            bodies.add(key)
            previous.update(h)
            for style, blob in zip(last.STYLES, pictures, strict=True):
                append(
                    blob,
                    dict(
                        group=name,
                        idx=j,
                        source_id=u,
                        text=t,
                        kind=style,
                        geometry=lines,
                        font=face.index,
                        size=face.pt,
                    ),
                )
            c.update(count=1, letters=len(t))
            if c["count"] == 12:
                break
        print(name, c["count"], c["visited"], flush=True)
        result[name] = c
    return result


def art_pages(append):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    app = QApplication([])
    assert app
    data = past.authenticate(OLD)
    assert sha(past.TRUTH) == data["private_truth"]
    prior = read(past.TRUTH)
    store = past.Art()
    removed = {v["bitmap"] for r in prior for v in r["original"]}
    scanned = {r["source"] for r in prior}
    used = {(r["text"], tuple(k["addr"] for k in r["original"])) for r in prior}
    assert len(removed) == 55
    drawings = {}

    def item(key):
        if key not in drawings:
            content = store[key]
            with Image.open(BytesIO(content)) as gif:
                image = Glyph.from_image(gif)
            drawings[key] = dict(
                addr=key,
                size=[image.width, image.height],
                bitmap=image.digest,
                file=past.digest(content),
            )
        return drawings[key]

    counts = {}
    kinds = Counter()
    pictures = Counter()
    pairs = 0
    for name in past.material():
        ed = edition((past.ROOT / "source" / name).read_bytes(), store)
        pos = []
        ordinary = []
        rows = ed.book.entries
        cc = Counter()
        for idx, row in enumerate(rows):
            if row.issue or not 20 <= len(row.text) <= 180:
                continue
            address = (past.digest(row.text.encode()), tuple(row.sources))
            if address in used:
                continue
            used.add(address)
            if not row.sources:
                ordinary.append(idx)
                continue
            try:
                images = [item(key) for key in row.sources]
            except KeyError:
                cc["unresolved"] += 1
                continue
            if any(k["bitmap"] in removed for k in images):
                cc["old"] += 1
                continue
            pos.append(idx)
        cc["available"] = len(pos)
        for chosen in pos:
            if not ordinary:
                break
            other = min(ordinary, key=lambda j: (abs(len(rows[j].text) - len(rows[chosen].text)), j))
            ordinary.remove(other)
            members = []
            for idx in (chosen, other):
                row = rows[idx]
                drawn = [item(k) for k in row.sources]
                a, rects = past.reflow(store, dict(text=row.text, drawings=drawn), past.SANS, 24)
                payload = png(Image.fromarray(a))
                exact = [past.tight(a, t) for t in rects]
                assert all(exact) and len(exact) == len(drawn)
                values = ed.addresses[idx]
                assert len(values) == len(drawn)
                types = [
                    "unspecified" if not c else "private" if is_private(c) else "declared"
                    for c in values
                ]
                members.append(
                    (
                        payload,
                        dict(
                            group=name,
                            idx=idx,
                            kind="illustrated" if drawn else "plain",
                            source_id=pairs,
                            text=row.text,
                            art=drawn,
                            category=types,
                            boxes=rects,
                            ink=exact,
                            diplomatic=ed.supplied(idx, private=True),
                        ),
                    )
                )
            keys = {past.digest(b) for b, _ in members}
            if len(keys) != 2 or keys.intersection(scanned):
                cc["same_print"] += 1
                continue
            scanned.update(keys)
            for payload, record in members:
                append(payload, record)
                kinds.update(record["category"])
                pictures.update(r["bitmap"] for r in record["art"])
                cc["sites"] += len(record["art"])
            pairs += 1
            cc["accepted"] += 1
        counts[name] = cc
        print(name, cc, flush=True)
    assert removed.isdisjoint(pictures)
    return dict(
        works=sum(bool(c["accepted"]) for c in counts.values()),
        files=counts,
        pairs=pairs,
        sites=sum(pictures.values()),
        pictures=len(pictures),
        repeated=sum(n > 1 for n in pictures.values()),
        categories=kinds,
    )


def roster(pin):
    if not pin or sha(ROSTER) != pin:
        raise ValueError("Supply the original material receipt")
    record = read(ROSTER)
    if record["bindings"] != inputs() or sha(PIXELS) != record["pixels"]:
        raise ValueError("Changed source")
    return record


def images(pin):
    info = roster(pin)
    with ZipFile(PIXELS) as z:
        assert z.namelist() == info["images"]
        for key in z.namelist():
            data = z.read(key)
            if key != past.digest(data):
                raise ValueError("Different page")
            yield key, data


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert pin == STUDY and not ROSTER.exists() and not SEALED.exists()
    bindings = inputs()
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as root:
        folder = Path(root)
        records = []
        keys = set()
        with ZipFile(folder / PIXELS.name, "w") as z:

            def append(data, row):
                key = past.digest(data)
                assert key not in keys
                keys.add(key)
                z.writestr(ZipInfo(key), data)
                records.append(dict(id=len(records), key=key, **row))

            plain = text_pages(append)
            book = art_pages(append)
        refs = save_rows(folder / REFERENCE.name, records)
        assert list(load_rows(folder / REFERENCE.name, refs)) == [
            dict(r, geometry=[list(s) for s in r["geometry"]]) if "geometry" in r else r for r in records
        ]
        with ZipFile(folder / PIXELS.name) as z:
            assert all(past.digest(z.read(k)) == k for k in z.namelist())
        assert inputs() == bindings
        folder.rename(SEALED)
    write(
        ROSTER,
        dict(
            bindings=bindings,
            pixels=sha(PIXELS),
            reference=refs,
            images=[r["key"] for r in records],
            documents=plain,
            cbeta=book,
            cost=receipt(cg, start),
        ),
    )
    print("Source seal", len(records), sha(ROSTER), book["sites"], book["pictures"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
