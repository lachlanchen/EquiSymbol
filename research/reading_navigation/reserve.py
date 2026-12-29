"""Seal all three source panels without access to any model score."""

from base64 import b64decode, b64encode
from collections import Counter
import sys
from . import study as s, passages as h
from .study import o, c
from .passages import ink


def reserve(meta):
    seen = Counter()
    called = set()
    codes = set()
    ids = set()
    targets = {}
    old = {
        (y["metadata"]["member"], y["metadata"]["line"]): (x, y)
        for x, y in zip(
            o.content(meta, "sources.gz"), o.content(meta, "targets.gz"), strict=True
        )
    }
    assert len(old) == 1083
    marks = h.Marks(h.array(meta, "tiles"))
    proposed = []
    committed = []
    for member, i, row in ink.raw_dev():
        location = member, i
        key = ink.identity(member, row)
        from_old = old.pop(location, None)
        q = h.grammar(row) if not from_old else row["question"].strip()
        if not q:
            continue
        seen["previous" if from_old else "same_type"] += 1
        original = ink.retrieve(q, row["documents"])
        qq = marks.print(q)
        if not original or "\0" in qq or "\0" in (first := marks.print(original[0])):
            assert not from_old
            seen["no_original"] += 1
            continue
        options, preferred = ink.references(row)
        if from_old:
            x, y = from_old
            assert (
                key == y["metadata"]["id"]
                and x["panel"] == y["panel"]
                and x["i"] == y["i"]
            )
            assert marks.physical(b64decode(x["p"])) == first
            assert marks.physical(b64decode(x["q"])) == qq
            assert [b64decode(k) for k in y["alternatives"]] == options
            preferred = b64decode(y["canonical"])
            assert preferred in options
        elif not preferred:
            seen["no_reference"] += 1
            continue
        lines = h.windows(row, marks, seen)
        if not lines:
            seen["no_complete_window"] += 1
            assert not from_old
            continue
        norm = ink.normalized(q)
        rank = c.digest("navigation/v1/" + key)
        titles = key.split("/")[0]
        source = dict(
            id=key,
            member=member,
            line=i,
            collection=titles,
            norm=norm,
            q=qq,
            original=first,
            address=original[1:],
            windows=list(lines),
            offsets=list(lines.values()),
            rank=rank,
        )
        targets[key] = dict(
            id=key,
            canonical=b64encode(preferred).decode(),
            alternatives=[b64encode(value).decode() for value in options],
        )
        if from_old:
            committed.append(dict(source, panel=x["panel"], i=x["i"]))
            called.add(norm)
            codes.add(qq)
            ids.add(key)
        else:
            proposed.append(source)
    assert not old
    print("development", seen, "queued", len(proposed), flush=True)
    all_rows = proposed + committed
    prior_q, prior_p, overlap = h.previous(
        meta,
        (x["q"] for x in all_rows),
        (p for x in all_rows for p in [x["original"], *x["windows"]]),
    )
    rows = sorted(committed, key=lambda x: (s.PANELS.index(x["panel"]), x["i"]))
    n = 0
    for item in sorted(proposed, key=lambda x: x["rank"]):
        if n >= 1024:
            break
        if item["id"] in ids or item["norm"] in called or item["q"] in codes:
            seen["repeat"] += 1
        elif item["q"] in prior_q or item["original"] in prior_p:
            seen["prior_original"] += 1
        else:
            ids.add(item["id"])
            codes.add(item["q"])
            called.add(item["norm"])
            rows.append(dict(item, panel="further", i=n))
            n += 1
    assert n >= 512 and len(ids) == len(rows)
    stats = {}
    for panel in s.PANELS:
        group = h.matches(rows, panel)
        assert [x["i"] for x in group] == list(range(len(group)))
        for i, x in enumerate(group):
            x["old_pages"] = sum(k in prior_p for k in x["windows"])
            x["clean"] = (
                not x["old_pages"]
                and x["q"] not in prior_q
                and x["original"] not in prior_p
            )
            x["donor"] = next(
                (i + k) % len(group)
                for k in range(1, len(group))
                if group[(i + k) % len(group)]["q"] != x["q"]
            )
        stats[panel] = dict(
            n=len(group),
            clean=sum(x["clean"] for x in group),
            old_windows=sum(x["old_pages"] for x in group),
            original_outside=sum(x["original"] not in x["windows"] for x in group),
            windows=sum(len(x["windows"]) for x in group),
            maximum=max(len(x["windows"]) for x in group),
            collections=Counter(x["collection"] for x in group),
        )
    return (
        marks,
        rows,
        [targets[x["id"]] for x in rows],
        dict(panels=stats, exposure=overlap, screen=seen),
    )


def main(count):
    assert count == s.COUNT
    t, b = s.begin("reserve", s.R / "reserve.py", *h.SOURCES)
    meta = s.sources()
    marks, rows, targets, summary = reserve(meta)
    files = {
        "pages.gz": c.rows(s.W / "pages.gz", rows),
        "answers.gz": c.rows(s.W / "answers.gz", targets),
    }
    assert list(s.records(dict(files=files), "pages.gz")) == [
        c.orjson.loads(c.orjson.dumps(x)) for x in rows
    ]
    assert list(s.records(dict(files=files), "answers.gz")) == targets
    h.manifest(files, "pages.npy", marks.matrix())
    print(summary["panels"], flush=True)
    s.publish(
        "reserve",
        t,
        b,
        files=files,
        count=count,
        archive=meta["archive"],
        roster=s.ROSTER,
        rows=len(rows),
        **summary,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
