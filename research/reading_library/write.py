"""Issue real enquiries on ranked photographs, sharing identical calls only."""

from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import torch

from equisymbol.document_eye import session, observe, pages
from research.document_eye import evidence as e, package
from research.document_eye.study import s
from . import study as b, retrieval, search
from .study import c

K = 256
INK = "replies.zip"
LEDGER = "writers.gz"
ARMS = ("wide", "guided", "full", "bigram", "patch", "other_p")
CORE = ("written.eqg", "written.png", "decisions.eqg")


def order(i):
    k = i % len(ARMS)
    return ARMS[k:] + ARMS[:k]


def requests(i, units, ranks):
    positive = units[i]["page"]
    cases = {
        "wide": positive,
        "guided": positive,
        "other_p": units[(i + 1) % len(units)]["page"],
    }
    cases.update({k: int(ranks[k][i, 0]) for k in ("full", "bigram", "patch")})
    return [(k, cases[k], "guided" if k == "guided" else "wide") for k in order(i)]


def sources(model, net, ordered, docs, camera, photos):
    def page(n):
        u = ordered[n]
        details = docs[n]
        x, h = e.load(camera, n)
        assert h == details["digest"] and u["sha"] == details["source"]
        picture = pages.photo(b.pixel(photos, u))
        key = pages.identity(picture)
        assert key == details["identity"]
        view = observe.View(picture.size, x["boxes"], x["mark"], details["before"])
        return pages.Page(picture, view, "photograph", net.stamp, key)

    assert model["reader"] == net.stamp
    return page


def ask(app, q, read, i, n, mode, album):
    start = search.now()
    source = read(n)
    opened = search.now()
    reply = app.ask(q, page=source, mode=mode)
    done = search.now()
    r = reply.record
    a = r["written"][mode]
    assert (
        r["evidence"]["source"]["rgb"] == source.key
        and a["question"] == r["evidence"]["question"]["rgb"]
    )
    core = {}
    for k in CORE:
        v = reply.files[mode + "-" + k]
        assert a["files"][k] == c.digest(v)
        core[k] = a["files"][k]
        album.writestr(ZipInfo(f"{i}/{mode}/{n}/{k}"), v)
    a["files"] = core
    return dict(
        record=a,
        seconds=done - start,
        opened=opened - start,
        source=source.key,
        page=n,
        mode=mode,
    )


def run(dst, app, album, model, roster, units, ranks):
    ordered = sorted(units, key=lambda u: u["page"])
    docs = list(b.rows(model, search.IMAGES))
    queries = list(b.rows(model, search.QUERIES))
    with ZipFile(b.file(model, search.BANK)) as camera, ZipFile(
        b.file(roster, b.PHOTOS)
    ) as photos:
        read = sources(model, app.eye, ordered, docs, camera, photos)
        for i, u in enumerate(units[:K]):
            requests_made = {}
            chosen = {}
            q = pages.printed(u["binary"])
            for key, n, mode in requests(i, units, ranks):
                name = f"{mode}/{n}"
                if name not in requests_made:
                    made = ask(app, q, read, i, n, mode, album)
                    assert made["record"]["question"] == queries[i]["identity"]
                    requests_made[name] = made
                chosen[key] = name
            dst.append(
                dict(
                    index=i,
                    question=u["ink"],
                    source=u["sha"],
                    physical=requests_made,
                    arms=chosen,
                )
            )
            if (i + 1) % 8 == 0:
                print(
                    i + 1,
                    "questions",
                    sum(len(x["physical"]) for x in dst),
                    "calls",
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )


def main(pin):
    tick, bound = b.start(
        "write",
        b.R / "write.py",
        b.R / "retrieval.py",
        b.path("seal"),
        b.path("search"),
        b.S / "session.py",
        b.S / "alignment.py",
        b.S / "companion.py",
        b.S / "glance.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        *package.contract(),
        "equisymbol/language.py",
        "equisymbol/reading_recipes.py",
        "equisymbol/visual_dialogue/surface.py",
        "equisymbol/visual_dialogue/sightline.py",
        "equisymbol/visual_dialogue/reading_field.py",
        gpu=True,
    )
    assert not torch.cuda.is_initialized()
    _, model, roster, units, _, ranks = retrieval.opened(pin)
    data = []
    initial = s.energy()
    start = perf_counter()
    with session.open_reader(writer=True, pin=model["reader"]) as app:
        info = app.about
        loaded = search.now()

        def compute(f):
            with ZipFile(f, "w") as archive:
                run(data, app, archive, model, roster, units, ranks)

        ink = c.install(b.W / INK, compute)
        done = search.now()
        measure = s.measure(initial)
    assert len(data) == K and all(len(r["arms"]) == len(ARMS) for r in data)
    files = {INK: ink, LEDGER: c.rows(b.W / LEDGER, data)}
    b.publish(
        "write",
        tick,
        bound,
        files=files,
        seal=pin,
        n=len(data),
        arms=ARMS,
        measured=measure,
        system=info,
        logical=K * len(ARMS),
        physical=sum(len(r["physical"]) for r in data),
        load_s=loaded - start,
        writing_s=done - loaded,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
