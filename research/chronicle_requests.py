"""Pre-inference roster. Keep the earlier illustrated archive private."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sys
import sqlite3

from radial import form_ink as ink
from radial.stream_shelf import Page, file_hash
from research import render_chronicle as drawings
from research import chronicle_sources as src
from research import chronicle_prompts as templates

PUBLIC = src.PUBLIC
HERE = drawings.STORE
WIKI = Path("../ImagizedLanguageModel/references/evidence/character_history_cross_source/sources.json")
OLDER = Path("evidence/stream-v1/history/sources.json")
PREVIOUS = Path("evidence/stream-v1/illustrated/panel.json")
FORM = Path("evidence/stream-v1/shelf/fit.json")
SHELF = HERE.parents[1] / "shelf/fit.db"
PLATES = HERE.parents[1] / "heritage/fit.bits"
SOURCE = HERE.parents[1] / "illustrated"
EDITION = HERE / "illustrated.json"
RESERVE = PUBLIC / "reservation.json"
PRIVATE = HERE / "questions.json"
REQUIRED = {
    WIKI: "912fd2ce09fd44f34debc519465929a09d313da5c02f5a5281d58ce45f1328d4",
    FORM: "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6",
    OLDER: "95c3380ea58031e29e1352b3fd32b9112c8ad8a7d012a73c343e3a37fcadfdee",
    PREVIOUS: "37e2d2de593c755452f88ff253612ed9f8696bad915d23dd68b6685a28aad4f0",
    PUBLIC / "comparison.md": drawings.STUDY,
    PUBLIC / "addresses.md": "7ddb7e742c56243bd5629ba24b7ab4d5ecb7d3bfc4fb970793201c0ca5d5a6ff",
    Path(
        "research/chronicle_prompts.py"
    ): "3fd2791d212fbdc07a74d3ce6680c4feda4202f772e66a7da9322db4f1fbd9be",
}
HELD = {
    c["match_rank"]
    for f in (PREVIOUS, OLDER)
    for item in src.unpack(f)["samples"].values()
    for c in item["cases"]
}


def assert_hash(f, pin):
    if not pin or file_hash(f) != pin:
        raise ValueError("Changed input " + str(f))


def prior(c):
    return src.sha(("two-forms-v1/" + c).encode()) in HELD


def forms(c):
    try:
        return [ink.print_cell(c, face) for face in range(2)]
    except ValueError:
        return None


def build_legacy():
    pins = src.unpack(FORM)
    assert_hash(SHELF, pins["index"])
    assert_hash(PLATES, pins["tiles"])
    printable = 0
    entries = []
    frequencies = Counter()
    with sqlite3.connect(SHELF.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as con:
        for n, z in con.execute("select name,payload from pages where length(name)=1 order by name"):
            p = Page.from_bytes(z)
            slots = {}
            if n != p.head:
                continue
            for item in p.pictures:
                v = item["stage"]
                if v in ink.NAMES and item["c"] == n and v not in slots:
                    slots[v] = item
                    frequencies[item["source"]] += 1
            if not slots:
                continue
            ok = True
            try:
                ink.print_cell(n)
            except ValueError:
                ok = False
            printable += int(ok)
            entries.append(dict(head=n, slots=slots, printed=ok))
    src.save(EDITION, entries)
    print("private directory", len(entries), printable, file_hash(EDITION), frequencies, flush=True)
    return entries, dict(
        index=pins["index"],
        tiles=pins["tiles"],
        sha256=file_hash(EDITION),
        titles=len(entries),
        primary_print=printable,
        from_source=dict(frequencies),
    )


def seen(pin):
    edition = drawings.frozen(pin)
    return {c for x in edition["entries"] for c in [x["head"], *x["aliases"]]}


def held(pin):
    data = src.unpack(RESERVE)
    if file_hash(RESERVE) != pin or file_hash(Path(__file__)) != data["sampler"]:
        raise ValueError("Expected original roster")
    assert_hash(PRIVATE, data["source"])
    assert_hash(EDITION, data["legacy"]["sha256"])
    for path, digest in data["bindings"].items():
        assert_hash(path, digest)
    return data


def legacy_inputs():
    panel = src.unpack(PREVIOUS)
    out = []
    for part in ("standard", "change"):
        q = panel["samples"][part]
        f = SOURCE / (part + "-inputs.json")
        assert_hash(f, q["inputs"])
        for j, (item, v) in enumerate(zip(src.unpack(f), q["cases"], strict=True)):
            c = item["typed"]
            assert (
                item["id"] == v["id"]
                and prior(c)
                and src.sha(item["question"].encode()) == v["question"]
            )
            assert src.sha(("two-forms-v1/" + c).encode()) == v["match_rank"]
            req = [ink.NAMES.index(n) for n in v["answer_classes"]]
            common = dict(
                rank=j,
                lang=v["language"],
                original=v["id"],
                request=req,
                template=0,
                targets=v["target_sha"],
            )
            out.append(
                dict(
                    split="legacy",
                    id=part + "-" + str(j),
                    kind=part,
                    question=c + " " + item["question"],
                    at=0,
                    **common,
                )
            )
            if part == "change":
                s = item["direct"]
                assert src.sha(s.encode()) == v["direct"]
                m = re.search("[“‘](.)[”’]", s)
                assert m and m[1] == c
                out.append(
                    dict(
                        split="direct",
                        id="direct-" + str(j),
                        kind="direct",
                        question=s,
                        at=m.start(1),
                        **common,
                    )
                )
    assert len(out) == 192
    return out


def make_index(entries, face):
    rows = []
    bad = 0
    for i, x in enumerate(entries):
        for c in [x["head"], *x.get("aliases", [])]:
            try:
                rows.append((i, ink.print_cell(c, face)))
            except ValueError:
                bad += 1
    return ink.Directory(rows), bad


def rank(c, mark="witness-check-v1/"):
    return src.sha((mark + c).encode())


def present(x):
    return [j for j, n in enumerate(ink.NAMES) if n in x["slots"]]


def enroll(entries):
    indices = [make_index(entries, face) for face in range(2)]

    def ok(i, c):
        p = forms(c)
        return p is not None and all(
            index.find(g) == i for (index, _), g in zip(indices, p, strict=True)
        )

    selected = []
    counts = {}
    for stage, limit in ((3, 96), (2, 96), (1, 64)):
        v = [
            (x["head"], present(x))
            for i, x in enumerate(entries)
            if len(x["slots"]) == stage and ok(i, x["head"])
        ]
        eligible = sorted(v, key=lambda item: rank(item[0]))
        selected += eligible[:limit]
        counts[stage] = dict(eligible=len(v), selected=min(len(v), limit))
    deployed = {c for x in entries for c in (x["head"], *x["aliases"])}
    missing = []
    for c in sorted(map(chr, range(0x4E00, 0xA000)), key=lambda t: rank(t, "missing-check-v1/")):
        if c in deployed or prior(c):
            continue
        p = forms(c)
        if p and all(
            g not in ix.ambiguous and ix.find(g) is None for g, (ix, _) in zip(p, indices, strict=True)
        ):
            missing.append((c, []))
        if len(missing) == 96:
            break
    assert len(missing) == 96 and selected
    info = dict(
        by_stage=counts,
        missing=len(missing),
        directory=[
            dict(usable=len(ix.values), ambiguous=len(ix.ambiguous), unprinted=n) for ix, n in indices
        ],
    )
    return selected, missing, info


def edits(cases, enrolled, entries):
    by = {x["head"]: x for x in entries}
    out = []
    for r in cases:
        if r["split"] != "page" or r["kind"] == "bare":
            continue
        pos = r["rank"]
        c, enabled = enrolled[pos]
        i = next(
            (
                i
                for i in range(pos + 1, pos + len(enrolled))
                if enrolled[i % len(enrolled)][1] == enabled
            ),
            None,
        )
        if i is not None:
            other = enrolled[i % len(enrolled)][0]
        else:
            other = enrolled[(pos + 1) % len(enrolled)][0]
        q = r["question"]
        m = r["at"]
        assert q[m] == c != other
        x = dict(
            r,
            split="switch",
            id="switch-" + r["id"],
            original=r["id"],
            question=q[:m] + other + q[m + 1 :],
        )
        if r["kind"] == "overview":
            x["request"] = present(by[other])
        out.append(x)
        for u in by[c]["aliases"]:
            if forms(u):
                out.append(
                    dict(
                        r,
                        split="simplified",
                        id=f"alias-{ord(u)}-" + r["id"],
                        original=r["id"],
                        question=q[:m] + u + q[m + 1 :],
                    )
                )
    return out


def verify():
    if not __debug__:
        raise ValueError("Require checks")
    for f, pin in REQUIRED.items():
        assert_hash(f, pin)
    assert len(HELD) == 352


def reserve(art):
    verify()
    archive = drawings.frozen(art)
    old, detail = build_legacy()
    legacy = legacy_inputs()
    eligible = set(x["head"] for x in old)
    assert all(v["question"][v["at"]] in eligible for v in legacy)
    wiki = set(x["head"] for x in src.unpack(WIKI)["files"])
    entries = archive["entries"]
    present_rows, missing, meta = enroll(entries)
    page = list(templates.prompts(present_rows, "page"))
    absent = list(templates.prompts(missing, "absent"))
    added = edits(page, present_rows, entries)
    public = page + absent + added
    cases = public + legacy
    assert len({r["id"] for r in cases}) == len(cases)
    for r in cases:
        assert 1 <= len(r["question"]) <= ink.MAXLEN
        assert len(r["request"]) == len(set(r["request"]))
        if not all(forms(c) for c in r["question"]):
            raise ValueError("Missing query ink")
    fonts = {n: file_hash(ink.load_font(n)[2]) for n in ink.FACE + ink.FALLBACK}
    titles = [c for c, _ in present_rows]
    meta.update(
        earlier_all=sum(map(prior, titles)),
        in_legacy=sum(c in eligible for c in titles),
        in_45=sum(c in wiki for c in titles),
        shared_ink=sum(ink.print_cell(c, 0) == ink.print_cell(c, 1) for c in titles),
        families=len(titles),
    )
    src.save(PRIVATE, cases)
    report = dict(
        plates=art,
        selection=meta,
        legacy=detail,
        source=file_hash(PRIVATE),
        by_split=Counter(x["split"] for x in cases),
        longest=max(len(r["question"]) for r in cases),
        public=public,
        ink=fonts,
        bindings={
            str(f): file_hash(f)
            for f in [
                *REQUIRED,
                Path("radial/form_ink.py"),
                Path("research/render_chronicle.py"),
                drawings.RECEIPT,
            ]
        },
        sampler=file_hash(Path(__file__)),
    )
    src.save(RESERVE, report)
    print("reserved", file_hash(RESERVE), report["by_split"], meta, flush=True)


if __name__ == "__main__":
    reserve(sys.argv[1])
