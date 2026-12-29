"""Screen the original training windows against the remaining development set."""

from base64 import b64encode
from collections import Counter
from zipfile import ZipFile

import numpy as np
from research.reading_navigation import passages as h
from research.reading_on import origin as ink
from . import study as s
from .study import c, nav


def unpack(data):
    return data.tobytes().decode("utf-16le").rstrip("\0")


def training(table, screen):
    """Compare with normalized questions using the actual TRAIN file addresses."""
    for i, group in enumerate(("search", "zhidao")):
        expected = {
            int(a["line"]): unpack(a["q"]) for a in table[table["collection"] == i]
        }
        with ZipFile(nav.o.DU) as archive, archive.open(
            "raw/trainset/" + group + ".train.json"
        ) as stream:
            for j, line in enumerate(stream):
                if j in expected:
                    q = c.orjson.loads(line)["question"].strip()
                    yield ink.normalized(q), screen.print(q), expected.pop(j)
        assert not expected


def touch(windows, traces):
    fragments = {sig for w in windows for sig in h.aligned(w)}
    exact, matched = set(), set()
    for line in traces:
        if line in windows:
            exact.add(line)
        for start in range(len(line) - 31):
            little = line[start : start + 32]
            if little in fragments:
                matched.add(little)
    rejected = {
        w for w in windows if w in exact or any(v in matched for v in h.aligned(w))
    }
    return rejected, dict(
        anchors=len(fragments),
        shared=len(matched),
        whole=len(exact),
        removed=len(rejected),
    )


def enroll(marks, prior, cases):
    """Recover the pages from the same source records used before."""
    _, table, shapes = s.lessons()
    assert np.array_equal(h.array(prior, "tiles"), shapes[: prior["bank"]])
    total = 0
    trained = set()
    query = set()
    for norm, q, expected in training(table, marks):
        assert expected == q
        trained.add(norm)
        query.add(q)
        total += 1
    assert total == len(table)
    previous = {r["id"]: r for r in cases}
    norms = {r["norm"] for r in cases}
    images = set()
    counts = Counter()
    bank = np.load(
        nav.file(nav.read("reserve", s.PREVIOUS), "pages.npy"), allow_pickle=False
    )
    back = [None, *[marks.known(bytes(tile)) for tile in bank]]

    def convert(pg):
        return "".join(back[ord(x)] for x in pg)

    for old in cases:
        images.add(convert(old["q"]))
    candidates = {}
    available = []
    oldcollection = []
    for member, line, row in ink.raw_dev():
        counts["dev"] += 1
        key = ink.identity(member, row)
        old = previous.pop(key, None)
        if old:
            assert old["member"] == member and old["line"] == line
            if old["panel"] != "further":
                continue
        question = h.grammar(row)
        if not question:
            assert not old
            continue
        norm = ink.normalized(question)
        asked = marks.print(question)
        if not old:
            if norm in norms or asked in images:
                counts["earlier_query"] += 1
                continue
            if norm in trained or asked in query:
                counts["train_query"] += 1
                continue
        original = ink.retrieve(question, row["documents"])
        if not original or "\x00" in asked or "\x00" in (p := marks.print(original[0])):
            assert not old
            continue
        options, answer = ink.references(row)
        if not answer:
            assert not old
            continue
        pool = h.windows(row, marks, counts)
        if not pool:
            assert not old
            continue
        item = dict(
            id=key,
            rank=c.digest("cross-page/1/" + key),
            member=member,
            line=line,
            collection=key.split("/")[0],
            q=asked,
            norm=norm,
            original=p,
            windows=list(pool),
            offsets=list(pool.values()),
        )
        assert key not in candidates
        candidates[key] = dict(
            id=key,
            canonical=b64encode(answer).decode(),
            alternatives=[b64encode(opt).decode() for opt in options],
        )
        if old:
            assert asked == convert(old["q"]) and p == convert(old["original"])
            assert item["windows"] == list(map(convert, old["windows"]))
            assert item["offsets"] == list(map(tuple, old["offsets"]))
            oldcollection.append(
                dict(
                    item,
                    i=old["i"],
                    clean=old["clean"],
                    donor=old["donor"],
                    panel="further",
                )
            )
        else:
            available.append(item)
    assert not previous
    oldcollection.sort(key=lambda x: x["i"])
    assert [v["i"] for v in oldcollection] == list(range(1024))
    counts["queried"] = len(available)
    windows = {p for a in available for p in a["windows"] + [a["original"]]}
    print(
        "source questions", len(available), "unique windows", len(windows), flush=True
    )
    seen, old_windows, stats = h.previous(prior, (x["q"] for x in available), windows)

    def supplier():
        for row in table["x"]:
            for x in row:
                if x[0]:
                    yield unpack(x)

    new_windows, span = touch(windows, supplier())
    blocked = old_windows | new_windows
    accepted = []
    for item in sorted(available, key=lambda x: x["rank"]):
        p = set(item["windows"]) | {item["original"]}
        if item["q"] in seen or item["original"] in old_windows:
            counts["follow_origin"] += 1
        elif old_windows & p:
            counts["follow_window"] += 1
        elif new_windows & p:
            counts["selector_overlap"] += 1
        elif item["q"] in images or item["norm"] in norms:
            counts["repeated"] += 1
        else:
            assert not blocked & p
            counts["eligible"] += 1
            if len(accepted) < 1024:
                assert item["q"] not in query and item["norm"] not in trained
                accepted.append(dict(item, clean=True, i=len(accepted), panel="fresh"))
            norms.add(item["norm"])
            images.add(item["q"])
    if len(accepted) < 2:
        accepted = []
    for i, item in enumerate(accepted):
        item["donor"] = (i + 1) % len(accepted)
    roster = accepted + oldcollection
    print("enrollment", counts, flush=True)
    return (
        roster,
        [candidates[a["id"]] for a in roster],
        dict(seen=counts, follow=stats, trained_windows=span, training_rows=total),
    )


def bundles(marks):
    with s.cmrc.edition() as q:
        meta, pages = q.inputs(s.PRINT)
        assert q.read("review", s.REVIEW)["verified"]
        assert len(pages) == 96
        records = []
        with q.archive(meta, "media.zip") as z:
            for i, row in enumerate(pages):
                p = marks.print(row["passage"])
                keys = [marks.print(r["q"]) for r in row["questions"]]
                assert not any("\0" in x for x in [p, *keys])
                photo = q.payload(z, row, "grid")
                n = len(p)
                cells = np.packbits(np.asarray(photo.convert("L")) < 128, axis=1)
                cells = (
                    cells.reshape(-1, 32, 32, 4).transpose(0, 2, 1, 3).reshape(-1, 128)
                )
                assert len(cells) >= n and not cells[n:].any()
                assert marks.physical(cells[:n].tobytes()) == p
                assert all(0 < len(k) <= 80 and len(k) + n + 3 <= 512 for k in keys)
                records.append(
                    dict(
                        id=row["id"],
                        index=i,
                        media=row["media"]["grid"],
                        page=p,
                        q=keys,
                        identities=[t["id"] for t in row["questions"]],
                    )
                )
        for i, v in enumerate(records):
            overlap = list(map(h.overlap, v["q"]))

            def score(j):
                return -sum(calc(records[j]["page"]) for calc in overlap), j

            similar = sorted((j for j in range(96) if j != i), key=score)[:7]
            v["group"] = sorted(
                [*similar, i],
                key=lambda j: c.digest("cross-page/bundle/" + str(records[j]["id"])),
            )
        return records


def archive(files, key, buf):
    files[key] = c.install(s.W / key, lambda f: np.save(f, buf, allow_pickle=False))
    assert np.array_equal(np.load(s.W / key, allow_pickle=False), buf)


def main():
    t, b = s.begin("reserve", s.R / "reserve.py", *h.SOURCES, nav.path("reserve"))
    prior = nav.sources()
    earlier = nav.read("reserve", s.PREVIOUS)
    _, _, trained = s.lessons()
    marks = h.Marks(trained)
    roster, golds, details = enroll(
        marks, prior, list(nav.records(earlier, "pages.gz"))
    )
    groups = bundles(marks)
    files = {
        k: c.rows(s.W / k, x)
        for k, x in (
            ("sources.gz", roster),
            ("labels.gz", golds),
            ("groups.gz", groups),
        )
    }
    archive(files, "images.npy", marks.matrix())
    panels = {}
    for cohort in s.PANELS[:2]:
        rows = h.matches(roster, cohort)
        assert [v["i"] for v in rows] == list(range(len(rows)))
        assert all(rows[a["donor"]]["q"] != a["q"] for a in rows)
        panels[cohort] = dict(
            n=len(rows),
            clean=sum(r["clean"] for r in rows),
            windows=sum(len(r["windows"]) for r in rows),
            collections=Counter(r["collection"] for r in rows),
        )
    print("panels", panels, flush=True)
    s.publish(
        "reserve",
        t,
        b,
        previous=s.PREVIOUS,
        teach=s.TEACH,
        printed=s.PRINT,
        source=s.REVIEW,
        panels=panels,
        groups=len(groups),
        fresh_enough=panels["fresh"]["n"] >= 256,
        files=files,
        prior=prior["archive"],
        images=len(marks.ids),
        **details,
    )


if __name__ == "__main__":
    main()
