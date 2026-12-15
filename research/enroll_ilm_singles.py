"""Fresh questions and new historical views, with explicit word and image exposure."""

from base64 import b64decode, b64encode
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter
import sys
import unicodedata
import numpy as np
import orjson

from radial.stream_shelf import Shelf
from radial.stream_edition import CAPTIONS, portfolio
from radial.stream_dialogue_binding import display, image
from radial.stream_exchange import dumps, loads
from research import stream_written_cases as plan, stream_shelf as shelf, stream_dialogue_panel as panel
from research import stream_reply_illustrations as aligned, locate_ilm_library as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

h = panel.h
BASE = previous.BASE / "singles"
LOCAL = previous.LOCAL / "singles"
PROTOCOL = "6f8ade5f225557048daa3e0ed757e25ef24c589e6200cd11d750a0ce9a4992dd"
INVENTORY = "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2"
EXCLUDE = "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0"
REHEARSAL = "a46a1d506aa3790f8ef2262ad5745b3c8163ecf7db7cd528c31fc7393eec05d9"
REG = BASE / "panel.json"
PROMPTS = LOCAL / "prompts.jsonl.gz"
LABELS = LOCAL / "key.jsonl.gz"
SPLITS = ("dev", "test")
LAYOUTS = ("intact", "substitute")
CODE = (
    "research/enroll_ilm_singles.py",
    "radial/stream_dialogue_binding.py",
    "radial/stream_edition.py",
    "research/stream_edition_data.py",
    "research/stream_dialogue_panel.py",
    "research/stream_shelf.py",
    "radial/stream_shelf.py",
)

FORMS = (
    (
        "Please show {c} with its pinyin and tone. Print a {a} example, followed by a {b} example, and quote the entry for the origin in English.",
        "I am reading about {c}. Give the character, its pinyin with tone marks, one {a} image then one {b} image and an English quotation on its origin.",
        "Write {c} and its toned pinyin, illustrate it in {a} and then {b}, and cite an English source on its formation.",
        "How did {c} develop? Name the character with its marked pinyin, give a {a} picture before a {b} picture and quote the formation in English.",
    ),
    (
        "想了解“{c}”的字形演变。请写出这个字及带声调的拼音，先给一张{a}字形，再给一张{b}字形，用英文引用资料说明来历。",
        "请给我看看{c}的写法和标调拼音，依次展示{a}、{b}各一例，并引一条英文原文说明造字由来。",
        "我在查{c}字。请写出字头和带声调的拼音，配上{a}和{b}字形各一张，按这个顺序，最后用英语引用其字源。",
        "这个字“{c}”怎么来的？请列字头、标调拼音，给一幅{a}，接着给一幅{b}，再用英文引用出处说明构形。",
    ),
)


def required(pin=PROTOCOL):
    if (
        not __debug__
        or pin != PROTOCOL
        or sha(BASE / "protocol.md") != pin
        or sha(shelf.INVENTORY) != INVENTORY
        or sha(panel.REPORT) != EXCLUDE
        or sha(previous.NOTE) != REHEARSAL
    ):
        raise ValueError("Original study, partitions and question roster required")
    return dict(
        study=pin,
        inventory=INVENTORY,
        previous=EXCLUDE,
        visits=REHEARSAL,
        illustrations=aligned.ORIGINAL,
        code={k: sha(k) for k in CODE},
    )


class Edition:
    """Read only the addressed original drawing, under its own archive checksum."""

    def __init__(self, part, fit, manager):
        bank = read(shelf.INVENTORY)["files"]
        img = part + ".bits"
        self.part = part
        self.fit = fit
        self.images = manager.enter_context(
            Shelf(
                shelf.SHELF / "fit.db", sha256=fit.identity, tiles=shelf.PRINT / img, tile_hash=bank[img]
            )
        )
        self.inventory = defaultdict(list)
        f = part + ".jsonl"
        if sha(shelf.PRINT / f) != bank[f]:
            raise ValueError("Image inventory changed")
        with (shelf.PRINT / f).open("rb") as src:
            for pos, r in enumerate(map(orjson.loads, src)):
                if r["stage"] >= 0:
                    stage = shelf.STAGES[r["stage"]]
                    if stage in CAPTIONS:
                        self.inventory[r["c"]].append(dict(r, stage=stage, part=part, line=pos))

    def picture(self, item):
        if item.get("part"):
            assert item["part"] == self.part
            return self.images.picture(item)
        return self.fit.picture(item)


def exposures():
    aligned.material()
    idx = np.load(aligned.HOME / "index.npy", allow_pickle=False)
    ids = set(map(int, idx[idx["task"] < 5]["row"]))
    groups = set()
    questions = set()
    with panel.PRIOR.open("rb") as f:
        for j, x in enumerate(map(orjson.loads, f)):
            questions.add(h(x["question"]))
            if j in ids:
                groups.add(x["group"])
                ids.remove(j)
    assert not ids
    pictures = set(read(aligned.HOME / "keys.json"))
    typed = np.load(aligned.HOME / "ink.npy", allow_pickle=False, mmap_mode="r")
    planes = {h(z.tobytes()) for z in typed}
    assert len(typed) == len(pictures) == 55829
    previous_groups, other, heads = panel.exclude(EXCLUDE)
    old = read(panel.KEY)
    old_ids = {v for s in old for v in s["images"]}
    assert not groups.intersection(previous_groups)
    return (
        groups,
        questions | {row["sha"] for row in panel.inputs(EXCLUDE)},
        previous_groups,
        heads,
        pictures,
        planes,
        old_ids,
        other,
    )


def pack(joint, p):
    b = dumps(joint.encode(p))
    assert joint.read(loads(b, joint)).cells.strip_labels() == p
    return b64encode(b).decode("ascii")


def unpack(joint, blob, digest):
    v = joint.read(loads(b64decode(blob, validate=True), joint)).cells.strip_labels()
    if v.fingerprint != digest:
        raise ValueError("Changed visual prompt")
    return v


def render(src, book, p, ordered, part, ordinal):
    head = p.head
    items = portfolio(p)
    out = {}
    for layout in LAYOUTS:
        f = display(src.joint, book, p, layout).surface.strip_labels()
        out[layout] = dict(page=f.fingerprint, n=len(f), wire=pack(src.joint, f))
    assert out["intact"]["page"] != out["substitute"]["page"]
    asks = []
    for z in range(2):
        f = (int(h("form/" + part + "/" + p.group)[:6], 16) + z) % 4
        for reverse in (0, 1):
            a, b = (CAPTIONS[items[k]["stage"]][z] for k in ordered[:: 1 - 2 * reverse])
            text = FORMS[z][f].format(c=head, a=a, b=b)
            q = src.paper(text)
            assert q == src.joint.alphabet.spelling.render(text.encode()).strip_labels()
            asks.append(
                dict(
                    language=z,
                    reverse=reverse,
                    form=f,
                    question=h(text),
                    source=q.fingerprint,
                    n=len(q),
                    wire=pack(src.joint, q),
                )
            )
    assert len(set(u["source"] for u in asks)) == len(asks) == 4
    return dict(split=part, ordinal=ordinal, questions=asks, pages=out)


def build(src, book, seen, used, counts):
    groups, questions, blocked, heads, fit, planes, old, prior = seen
    used_families, used_raw, used_plane = used

    def rank(head):
        return h("ilm/8125235/" + book.part + "/" + head)

    choices = []
    accepted = 0
    for head in sorted(book.inventory, key=rank):
        counts["heads"] += 1
        if (
            len(head) != 1
            or head in heads
            or not head.isprintable()
            or unicodedata.normalize("NFKC", head) != head
        ):
            continue
        page = book.fit.lookup(head)
        if page is None or page.head != head or page.group in blocked or page.group in used_families:
            continue
        if int(h("family/8125235/" + page.group), 16) % 2 != SPLITS.index(book.part):
            continue
        counts["assigned"] += 1
        tone, origin, _ = panel.edition.references(page)
        if tone is None or origin is None:
            continue
        counts["source"] += 1
        picks = {}
        for r in book.inventory[head]:
            if r["stage"] in picks:
                continue
            g = image(book, r)
            if g.digest in fit or panel.plane(g) in planes:
                counts["repeated_fit"] += 1
                continue
            if g.digest in old or panel.plane(g) in prior:
                counts["repeated_previous"] += 1
                continue
            picks[r["stage"]] = r
        if not picks:
            continue
        preferred = len(picks)
        for r in portfolio(page):
            picks.setdefault(r["stage"], r)
        if len(picks) < 2:
            continue
        page = replace(page, pictures=tuple(picks.values()))
        items = portfolio(page)
        assert len(items) == len(picks)
        order = sorted(range(len(items)), key=lambda i: (not bool(items[i].get("part")), i))[:2]
        current = [i for i in order if items[i].get("part")]
        assert len(current) == min(2, preferred)
        views = panel.views(book, items)
        img = [v.digest for v in views]
        variants = list(map(panel.plane, views))
        if (
            len(set(img)) != len(img)
            or len(set(variants)) != len(img)
            or old.intersection(img)
            or prior.intersection(variants)
        ):
            counts["collision"] += 1
            continue
        if used_plane.intersection(variants) or used_raw.intersection(img):
            counts["shared"] += 1
            continue
        assert not fit.intersection(img[i] for i in current) and not planes.intersection(
            variants[i] for i in current
        )
        if accepted >= 128:
            counts["beyond"] += 1
            continue
        packet = render(src, book, page, order, book.part, accepted)
        assert not questions.intersection(q["question"] for q in packet["questions"])
        key = dict(
            split=book.part,
            ordinal=accepted,
            family=page.group,
            record=h(page.text()),
            head=head,
            pronunciation=tone.text,
            statement=origin.quote(),
            order=order,
            new=len(current),
            fit=page.group in groups,
            images=img,
            planes=variants,
            items=list(items),
        )
        choices.append((packet, key))
        accepted += 1
        used_raw.update(img)
        used_plane.update(variants)
        used_families.add(page.group)
        counts.update(
            retained=1, both_new=int(len(current) == 2), group_in_training=int(key["fit"]), requests=4
        )
        for i in current:
            counts["requested_" + items[i]["source"]] += 1
    return choices


def project(z, k):
    return dict(
        split=z["split"],
        ordinal=z["ordinal"],
        family=h(k["family"]),
        record=k["record"],
        pictures=k["images"],
        new=k["new"],
        fit=k["fit"],
        questions=[{i: v for i, v in r.items() if i != "wire"} for r in z["questions"]],
        pages={name: {i: v for i, v in r.items() if i != "wire"} for name, r in z["pages"].items()},
    )


def authorize(pin):
    if not __debug__ or sha(REG) != pin:
        raise ValueError("Verify reservation first")
    doc = read(REG)
    if required() != doc["bindings"] or sha(PROMPTS) != doc["prompts"]:
        raise ValueError("Inputs or code changed")
    return doc


def requests(pin):
    doc = authorize(pin)
    for r, p in zip(load_rows(PROMPTS, doc["prompts"]), doc["cases"], strict=True):
        assert (r["split"], r["ordinal"]) == (p["split"], p["ordinal"])
        yield r


def main(protocol):
    start = perf_counter()
    root = cpu()
    if any(f.exists() for f in (PROMPTS, LABELS, REG)):
        raise FileExistsError("Reserved")
    bindings = required(protocol)
    src = plan.Sources()
    seen = exposures()
    used = (set(), set(), set())
    cases = []
    counts = {}
    with ExitStack() as stack:
        store = stack.enter_context(shelf.reader())
        for part in SPLITS:
            stats = Counter()
            volume = Edition(part, store, stack)
            cases.extend(build(src, volume, seen, used, stats))
            counts[part] = dict(stats)
            print(part, stats, flush=True)
    a = save_rows(PROMPTS, (x for x, _ in cases))
    b = save_rows(LABELS, (k for _, k in cases))
    assert list(zip(load_rows(PROMPTS, a), load_rows(LABELS, b), strict=True)) == cases
    eligible = all(counts[p].get("retained", 0) >= 32 for p in SPLITS)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REG,
        dict(
            bindings=bindings,
            counts=counts,
            prompts=a,
            labels=b,
            cases=[project(x, k) for x, k in cases],
            qualified=eligible,
            cost=cost,
        ),
    )
    print(sha(REG), eligible, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
