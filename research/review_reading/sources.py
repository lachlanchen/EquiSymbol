"""Read only source columns after both frozen training calibrations are available."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.turn_memory.emit import Payloads
from research.visual_reading import reserve as printing
from . import study as s
from .study import c
from .calibrate import print_page, cutoff
from .course import assemble


def authority(fitted):
    docs = {}
    for arm in s.ARMS:
        z = s.read("calibrate-" + arm, fitted[arm])
        assert z["arm"] == arm
        s.file(z, "calibrate-" + arm + ".zip")
        marked = list(s.entries(z, "calibrate-" + arm + ".jsonl.gz"))
        assert cutoff((v, v["refs"]) for v in marked) == z["tuned"]
        docs[arm] = z
    assert len({d["fit"] for d in docs.values()}) == 1
    return docs


def requests(rows):
    for view in s.VIEWS:
        for i, r in enumerate(rows):
            peer = rows[r["donor"]] if view == "other" else r
            assert r["i"] == i and r["domain"] == peer["domain"]
            if view == "other":
                assert r["title"] != peer["title"] and s.norm(r["page"]) != s.norm(
                    peer["page"]
                )
            yield dict(
                i=i,
                view=view,
                source=peer["i"],
                domain=r["domain"],
                id=r["id"],
                page=c.digest(peer["page"]) if view == "type" else peer["page_png"],
                question=c.digest(r["query"]) if view == "type" else r["query_png"],
            )


def keys(d, x):
    return dict(
        group=c.digest(d + "\n" + s.norm(x["title"])),
        page=c.digest(s.norm(x["context"])),
        query=c.digest(s.norm(x["question"])),
        verbatim=c.digest(x["question"]),
    )


def prior():
    old = {}
    fitted = {row["key"] for row in assemble()[0]}
    for d in s.DOMAINS:
        for a in ("train", "development"):
            src = s.raw(d, "train") if a == "train" else s.previous.raw_rows(d)
            for i, x in enumerate(src):
                for what, value in keys(d, x).items():
                    old.setdefault(a + "_" + what, set()).add(value)
                    if a == "train" and c.digest(f"{d}/{i}/{x['id']}") in fitted:
                        old.setdefault("optimized_" + what, set()).add(value)
    return old


def main(joint, review):
    t, b = s.begin(
        "sources",
        s.ROOT / "sources.py",
        s.ROOT / "calibrate.py",
        s.ROOT / "course.py",
        s.previous.ROOT / "study.py",
        s.path("calibrate-joint"),
        s.path("calibrate-review"),
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
    )
    frozen = dict(joint=joint, review=review)
    authority(frozen)
    s.previous.read("sources", s.DEVELOPMENT)
    seen = prior()
    font = printing.Print("en")
    b.update(
        c.pins(
            [font.path, s.previous.path("sources")]
            + [s.archive(d, k) for k in ("train", "test") for d in s.DOMAINS]
            + [s.previous.fetch(d) for d in s.DOMAINS]
        )
    )
    rows = []
    n = {}
    with ZipFile(s.WORK / s.PICS, "x", allowZip64=True) as z:
        save = Payloads(z)

        def picture(text):
            data = print_page(font, text)
            return save(data) if data else None

        for d in s.DOMAINS:
            local = []
            for j, x in enumerate(s.raw(d, "test")):
                page = s.previous.address(x["context"])
                query = s.previous.address(x["question"])
                ident = keys(d, x)
                overlap = {
                    name: ident[name.split("_", 1)[1]] in bank
                    for name, bank in seen.items()
                }
                primary = not overlap["train_page"] and not overlap["development_page"]

                def unknown(label):
                    return primary and not (
                        overlap["train_" + label] or overlap["development_" + label]
                    )

                item = dict(
                    i=len(rows),
                    domain=d,
                    ordinal=j,
                    id=c.digest(x["id"]),
                    title=ident["group"],
                    context=c.digest(x["context"]),
                    question=c.digest(x["question"]),
                    page=page,
                    query=query,
                    page_png=picture(page),
                    query_png=picture(query),
                    primary=primary,
                    unseen_question=unknown("query"),
                    unseen_title=unknown("group"),
                    overlap=overlap,
                )
                rows.append(item)
                local.append(item)
            for i, r in enumerate(local):
                r["donor"] = next(
                    y["i"]
                    for dist in range(1, len(local))
                    if (y := local[(i + dist) % len(local)])["title"] != r["title"]
                    and s.norm(y["page"]) != s.norm(r["page"])
                )
            n[d] = dict(
                n=len(local),
                primary=sum(r["primary"] for r in local),
                groups=len({r["title"] for r in local if r["primary"]}),
                unprinted=sum(
                    r["page_png"] is None or r["query_png"] is None for r in local
                ),
                unseen_question=sum(r["unseen_question"] for r in local),
                unseen_title=sum(r["unseen_title"] for r in local),
            )
            print(d, n[d], flush=True)
    assert sum(1 for req in requests(rows)) == len(rows) * 3
    overlap = {k: sum(r["overlap"][k] for r in rows) for k in seen}
    echo = Counter(r["title"] for r in rows if r["primary"])
    data = c.rows(s.WORK / s.SOURCE, rows)
    s.finish(
        "sources",
        t,
        b,
        calibration=frozen,
        files={s.PICS: c.sha(s.WORK / s.PICS), s.SOURCE: data},
        n=len(rows),
        primary=sum(echo.values()),
        groups=len(echo),
        summary=n,
        overlap=overlap,
        images=len(save.seen),
        columns=list(s.FIELDS),
        answers_read=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
