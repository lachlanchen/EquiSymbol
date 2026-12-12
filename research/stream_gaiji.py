"""Private CBETA source alignment. Publish only aggregate counts and addresses."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import os
import re
import time
import hashlib
import subprocess
import sys
from PIL import Image
from radial.stream_tei import edition, is_private, OBJECT
from radial.stream_folio import Glyph, Folio, png
from radial.stream_exchange import dumps, loads
from radial.stream_actions import Alphabet
from radial.stream_tape import Joint
from research.stream_mixed_material import language
from research.stream_inline_material import reflow, tight, SANS, digest
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/gaiji/")
LOCAL = Path(".local/stream-v1/gaiji/")
ROOT = Path(".local/stream-v1/materials/cbeta")
PLAN = "a75e0a4d6640d147da7845839dde8f4d30789ae7dd89a84b118bb31c6161b718"
REPO = "7a838f655fbcc8232caccf9c155857e658452779"
TREE = "9c20f25a8f36eb8ade31cbdcbb7eb0f92b54e510"
HAN = "b2b0a7ffeb2d79e03a9a0a65695b12b151e8f0ff"
VOLUMES = (1, 2, 3, 4, 5, 8, 12, 14, 15, 18, 19, 20, 21, 30, 33, 50, 54, 55, 85)
SOURCES = PUBLIC / "sources.json"
PAGES = LOCAL / "pages"
HEADER = LOCAL / "inputs.json"
TRUTH = LOCAL / "alignment.json"


def source_code():
    return {
        k: sha(k)
        for k in (
            "radial/stream_publication.py",
            "radial/stream_tei.py",
            "radial/stream_folio.py",
            "radial/stream_tape.py",
            "radial/stream_exchange.py",
            "research/stream_gaiji.py",
            "research/stream_inline_material.py",
        )
    }


def object_sha(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def material():
    tree = read(ROOT / "editions.json")
    if tree["sha"] != TREE or tree["truncated"] or sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("Different XML version or plan")
    table = [
        next(
            x
            for x in tree["tree"]
            if x["path"].startswith(f"T{i:02d}/")
            and x["type"] == "blob"
            and x["path"].endswith(".xml")
            and x["size"] <= 12 * 1024**2
        )
        for i in VOLUMES
    ]
    if read(ROOT / "source.json") != table:
        raise ValueError("Different volume allocation")
    result = {}
    for x in table:
        p = ROOT / "source" / Path(x["path"]).name
        b = p.read_bytes()
        if x["sha"] != object_sha(b) or len(b) != x["size"]:
            raise ValueError("Wrong publisher file")
        result[p.name] = digest(b)
    return result


class Art(dict):
    def __init__(self):
        super().__init__()
        self.path = ROOT / "gaiji-CB"
        self.hashes = {}
        records = subprocess.check_output(["git", "-C", str(self.path), "ls-tree", "-rz", HAN])
        for record in records.split(b"\0"):
            if not record:
                continue
            left, right = record.split(b"\t")
            name = right.decode("utf-8")
            if re.fullmatch(r"[0-9]{2}/CB[0-9]{5}[.]gif", name):
                self.hashes[name] = left.split()[-1].decode()

    def __missing__(self, name):
        if not re.fullmatch(r"CB[0-9]{5}", name):
            raise KeyError(name)
        addr = name[2:4] + "/" + name + ".gif"
        if addr not in self.hashes:
            raise KeyError(name)
        data = (self.path / addr).read_bytes()
        if self.hashes[addr] != object_sha(data):
            raise ValueError("Changed GIF")
        self[name] = data
        return data

    def read(self, name):
        return self[name]


def selected(ed, store, counts):
    pos = []
    neg = []
    distinct = set()
    for i, r in enumerate(ed.book.entries):
        counts["paragraphs"] += 1
        counts["external_sites"] += len(r.sources)
        if r.issue:
            counts["unsupported"] += 1
            continue
        if not 20 <= len(r.text) <= 180:
            counts["length"] += 1
            continue
        k = (r.text, r.sources)
        if k in distinct:
            counts["duplicate"] += 1
            continue
        distinct.add(k)
        if not r.sources:
            neg.append(i)
            continue
        try:
            for ident in r.sources:
                store[ident]
        except KeyError:
            counts["unresolved"] += 1
            continue
        counts["admissible"] += 1
        if len(pos) < 6:
            pos.append(i)
    out = []
    for i in pos:
        if not neg:
            raise ValueError("No negative in document")
        j = min(neg, key=lambda k: (abs(len(ed.book.entries[k].text) - len(ed.book.entries[i].text)), k))
        neg.remove(j)
        out.extend([i, j])
    return out


def check_ink(page, bank, joints):
    surface = page.surface.strip_labels()
    frames = list(surface.pages(24))
    reply = Folio.join(frames)
    if reply.fingerprint != surface.fingerprint:
        raise ValueError("changed page")
    check = {}
    for tag, joint in joints.items():
        wire = dumps(joint.encode(reply))
        actual = joint.read(loads(wire, joint))
        reply = actual.cells.strip_labels()
        kept = [pos for pos, _ in actual.objects]
        if kept != [p.index for p in page.pictures] or reply != surface:
            raise ValueError("Damaged artwork")
        text = "".join(joint.known(c) or OBJECT for c in reply.cells)
        if text != page.entry.text:
            raise ValueError("Ordinary text mismatch")
        check[tag] = dict(
            count=len(actual.addresses), keys=len(kept), hash=digest(wire), bytes=len(wire)
        )
    replacement = None
    if page.pictures:
        item = page.pictures[0]
        alt = next(z for z in bank if z.digest != item.glyph)
        changed = Folio(tuple(alt if k == item.index else c for k, c in enumerate(surface.cells)))
        for joint in joints.values():
            changed = joint.read(loads(dumps(joint.encode(changed)), joint)).cells.strip_labels()
            assert [
                i for i, (a, b) in enumerate(zip(surface.cells, changed.cells, strict=True)) if a != b
            ] == [item.index]
            assert changed.cells[item.index].digest == alt.digest
        replacement = changed.fingerprint
    return dict(replacement=replacement, tests=check, frames=[digest(x) for x in frames])


def authenticate(pin):
    if not pin or sha(SOURCES) != pin:
        raise ValueError("Need external source digest")
    h = read(SOURCES)
    if (
        h["plan"] != PLAN
        or h["archive"] != material()
        or h["code"] != source_code()
        or h["header"] != sha(HEADER)
    ):
        raise ValueError("Input roster changed")
    return h


def inputs(pin):
    h = authenticate(pin)
    entries = read(HEADER)
    assert len(entries) == h["totals"]["pages"]
    for i, r in enumerate(entries):
        assert set(r) == {"id", "source"} and i == r["id"]
        content = (PAGES / (r["source"] + ".png")).read_bytes()
        assert digest(content) == r["source"]
        with Image.open(BytesIO(content)) as im:
            assert im.mode == "L" and not im.info
            yield r, im.copy()


def main(pin):
    from PyQt5.QtWidgets import QApplication

    start = time.perf_counter()
    cg = cpu()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    if not app or pin != PLAN or SOURCES.exists():
        raise ValueError("fresh collection only")
    docs = material()
    assets = Art()
    _, native = language()
    spelling = native.alphabet.spelling
    joints = dict(native=native, qwen=Joint(Alphabet.qwen(spelling)))
    headers = []
    truth = []
    PAGES.mkdir(exist_ok=True, parents=True)
    census = {}
    all_images = Counter()
    all_keys = defaultdict(set)
    sites = Counter()
    names = Counter()
    swap = []
    charsets = Counter()
    for filename in docs:
        b = (ROOT / "source" / filename).read_bytes()
        ed = edition(b, assets)
        stats = Counter()
        members = selected(ed, assets, stats)
        pages = {i: ed.at(i, spelling.tiles) for i in members}
        swap.extend(p.surface.cells[m.index].anonymous() for p in pages.values() for m in p.pictures)
        if members and len(set(g.digest for g in swap)) < 2:
            raise ValueError("No independent shape for intervention")
        for idx in members:
            paragraph = pages[idx]
            body = paragraph.entry
            art = []
            for occurrence, declared in zip(paragraph.pictures, ed.addresses[idx], strict=True):
                obj = paragraph.surface.cells[occurrence.index]
                raw = assets[occurrence.file]
                with Image.open(BytesIO(raw)) as gif:
                    assert obj.anonymous() == Glyph.from_image(gif)
                art.append(
                    dict(
                        addr=occurrence.file,
                        size=[obj.width, obj.height],
                        file=occurrence.sha256,
                        index=occurrence.index,
                        bitmap=occurrence.glyph,
                    )
                )
                all_images[occurrence.glyph] += 1
                all_keys[occurrence.glyph].add(declared)
                names[occurrence.file] += 1
                charsets[
                    "unwritten" if not declared else "private" if is_private(declared) else "ordinary"
                ] += 1
            audit = check_ink(paragraph, swap, joints)
            a, areas = reflow(assets, dict(text=body.text, drawings=art), SANS, 24)
            assert len(areas) == len(art)
            gold = [tight(a, t) for t in areas]
            if not all(gold):
                raise ValueError("Invisible artwork")
            data = png(Image.fromarray(a))
            key = digest(data)
            (PAGES / (key + ".png")).write_bytes(data)
            head = dict(source=key, id=len(headers))
            headers.append(head)
            truth.append(
                dict(
                    **head,
                    group=filename,
                    rects=areas,
                    gold=gold,
                    source_index=idx,
                    paragraph=body.paragraph,
                    text=digest(body.text.encode()),
                    visual=paragraph.surface.fingerprint,
                    original=art,
                    spelling=digest(ed.supplied(idx, private=True).encode()),
                    **audit,
                )
            )
            stats["included"] += int(bool(art))
            sites["pages"] += 1
            sites["cells"] += len(body.text)
            sites["positive"] += int(bool(art))
            sites["sites"] += len(art)
            sites["frames"] += len(audit["frames"])
        census[filename] = dict(stats)
        print(filename, len(members), sites["sites"], round(time.perf_counter() - start, 1))
    sites.update(
        dict(
            works=sum(bool(s.get("included")) for s in census.values()),
            names=len(names),
            images=len(all_images),
            repeated_images=sum(k > 1 for k in all_images.values()),
            distinct_declared_over_one_image=sum(len(k) > 1 for k in all_keys.values()),
        )
    )
    write(HEADER, headers)
    write(TRUTH, truth)
    write(
        SOURCES,
        dict(
            plan=PLAN,
            release=REPO,
            tree=TREE,
            han=HAN,
            code=source_code(),
            archive=docs,
            graphics_index=sha(ROOT / "editions.json"),
            header=sha(HEADER),
            private_truth=sha(TRUTH),
            census=census,
            totals=sites,
            encodings=charsets,
            languages={
                k: {t: sum(r["tests"][k][t] for r in truth) for t in ("count", "keys", "bytes")}
                for k in joints
            },
            eligible=sites["positive"] >= 48 and sites["works"] >= 8,
            cost=receipt(cg, start),
        ),
    )
    print("reserved", sha(SOURCES), sites, charsets)


if __name__ == "__main__":
    main(sys.argv[1])
