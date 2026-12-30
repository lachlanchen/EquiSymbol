"""Run the user-facing visual reading session with fixed pictured documents."""

from collections import defaultdict, Counter
from time import perf_counter
import json
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np

from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import Folio
from equisymbol.visible_reply import Carrier
from . import reserve, study as s
from .study import c
from .reserve import FACES

RUNS = ("initial", "history", "photographed", "displaced")
CHANNELS = ("typed", "ids", "glyphs")
FILES = (
    *reserve.FILES,
    s.R / "emit.py",
    s.path("source"),
    "equisymbol/turn_reader.py",
    "equisymbol/turn_attention.py",
    "equisymbol/visible_reply.py",
    "equisymbol/document_eye/notice.py",
    "equisymbol/document_eye/placed.py",
    "equisymbol/window_system.py",
    "equisymbol/visual_dialogue/print_run.py",
    "radial/ilm/tokens.py",
    "radial/stream_folio.py",
)


def clean(s):
    return "".join(" " if x.isspace() else x for x in s)


def channel(k, text):
    if k == "typed":
        return clean(text)
    if k == "ids":
        ids = vocabulary().encode(clean(text))
        assert vocabulary().decode(ids) == clean(text)
        return list(ids)
    if k != "glyphs":
        raise KeyError(k)
    strip = Folio.typed(clean(text), lexicon().alphabet.spelling.tiles).strip_labels()
    comp = Carrier.make(lexicon(), strip)
    assert not comp.corrections and strip == comp.ink
    return comp.payload


def printq(font, request):
    pic, _ = font.print(request)
    return reserve.q.r.old.encode(pic, "clean")


def requests(records, images, fonts, i):
    article = records[i]
    other = article["donor"]
    texts = article["questions"]
    for face in FACES:
        pdf = images.read(article["media"][face])
        shifted = images.read(records[other]["media"][face])
        assert pdf != shifted
        eye = fonts[article["key"][:2], face]
        for j in range(2):
            # Both orders, two initial and two actual follow-up decisions.
            yield (
                face,
                pdf,
                i,
                [("initial", j, texts[j]), ("history", 1 - j, texts[1 - j])],
            )
            yield face, pdf, i, [("photographed", j, printq(eye, texts[j]))]
            yield face, shifted, other, [("displaced", j, texts[j])]
    for mode in CHANNELS:
        for j in range(2):
            try:
                page = channel(mode, article["passage"])
                prompt = channel(mode, texts[j])
            except ValueError:
                page = prompt = None
            yield "digital", page, i, [(mode, j, prompt)]


def fingerprint(obj):
    if isinstance(obj, bytes):
        return c.digest(obj)
    if isinstance(obj, str):
        return c.digest(obj)
    return c.digest(json.dumps(obj))


def name(which, i):
    return f"{which}/{i:03d}.zip"


def pack(file, records, images, fonts, i, model, network, bind):
    from equisymbol.follow_page import Book
    from torch.cuda import synchronize

    blobs = set()
    result = []
    with ZipFile(file, "w") as archive:

        def store(files):
            addresses = {}
            for key, value in files.items():
                tag = c.digest(value)
                if tag not in blobs:
                    blobs.add(tag)
                    archive.writestr(ZipInfo(tag), value)
                addresses[key] = tag
            return addresses

        for face, page, source, question_set in requests(records, images, fonts, i):
            book = None
            for turn, (mode, slot, question) in enumerate(question_set):
                a = dict(
                    mode=mode,
                    face=face,
                    slot=slot,
                    page=source,
                    original=fingerprint(page),
                    question=fingerprint(question),
                    turn=turn,
                )
                synchronize()
                before = perf_counter()
                try:
                    if page is None or question is None:
                        raise ValueError("Unavailable input form")
                    if not turn:
                        book = Book(model, network, page)
                    if book is None:
                        raise ValueError("Unavailable initial question")
                    reply = book.ask(question)
                    synchronize()
                    a.update(seconds=perf_counter() - before)
                except ValueError as err:
                    synchronize()
                    a.update(error=str(err), seconds=perf_counter() - before)
                    book = None
                else:
                    a.update(
                        output=reply.record,
                        document=book.page,
                        files=store(book.files | reply.files),
                    )
                result.append(a)
        assert (
            len(result) == 22
            and len({(v["mode"], v["face"], v["slot"]) for v in result}) == 22
        )
        archive.writestr(
            ZipInfo("index.json"),
            json.dumps(
                dict(
                    network=network,
                    bind=bind,
                    i=i,
                    id=records[i]["id"],
                    key=records[i]["key"],
                    results=result,
                    owner=c.cost(c.timeline())["invocation"],
                ),
                allow_nan=False,
                sort_keys=True,
            ).encode(),
        )


def read(z, i, source, network, bind):
    out = json.loads(z.read("index.json"))
    assert (out["i"], out["id"], out["key"], out["network"]) == (
        i,
        source["id"],
        source["key"],
        network,
    )
    assert out["bind"] == bind
    keys = {a for row in out["results"] for a in row.get("files", {}).values()}
    assert len(keys) == len(z.namelist()) - 1 and set(z.namelist()) == keys | {
        "index.json"
    }
    return out


def font_bank():
    return {
        (lang, face): reserve.q.r.printer(lang, face)
        for lang in ("en", "zh")
        for face in FACES
    }


def main(network, source, pin):
    import torch
    from equisymbol.follow_page import RELEASES
    from research.turn_memory import study as t

    assert network in ("english", "bilingual") and network in RELEASES
    if network == "english":
        from equisymbol.turn_reader import Reader
    else:
        from research.shared_turns import study as t
        from equisymbol.shared_turns import Reader
    now, bind = s.begin(
        network,
        *FILES,
        "equisymbol/follow_page.py",
        t.path("release"),
        *(["equisymbol/shared_turns.py"] if network == "bilingual" else []),
        gpu=True,
    )
    released = c.read(t.path("release"), pin)
    c.verify(released["bindings"])
    assert (
        released["reader"] == RELEASES[network]
        and released["verified"]
        and released["task"] == network
    )
    records = reserve.sources(s.read("source", source))
    fonts = font_bank()
    board = s.energy.energy()
    start = perf_counter()
    net = Reader.load(sha256=released["reader"], device="cuda", graphs=True)
    torch.cuda.synchronize()
    loaded = perf_counter()
    durations = defaultdict(list)
    failures = Counter()
    owners = set()
    paths = {}
    with ZipFile(reserve.RAW) as images:
        for i, d in enumerate(records):
            fn = name(network, i)
            if not (s.W / fn).exists():
                c.install(
                    s.W / fn,
                    lambda fd: pack(fd, records, images, fonts, i, net, network, bind),
                )
            paths[fn] = c.sha(s.W / fn)
            with ZipFile(s.W / fn) as z:
                doc = read(z, i, d, network, bind)
                owners.add(doc["owner"])
                for a in doc["results"]:
                    durations[a["mode"]].append(a["seconds"])
                    if "error" in a:
                        failures[a["mode"]] += 1
            if i % 16 == 15 or i == 0:
                print(
                    network,
                    i + 1,
                    round(perf_counter() - loaded, 2),
                    dict(failures),
                    flush=True,
                )

    def clock(values):
        rest = values[1:]
        return dict(
            first=values[0],
            n=len(values),
            sum=sum(values),
            median=float(np.median(rest)),
            p95=float(np.percentile(rest, 95)),
        )

    assert sum(map(len, durations.values())) == 5632
    s.finish(
        network,
        now,
        bind,
        board=board,
        release=pin,
        reader=released["reader"],
        source=source,
        files=paths,
        owners=len(owners),
        load_s=loaded - start,
        total_s=perf_counter() - start,
        requests=5632,
        clock={k: clock(v) for k, v in durations.items()},
        failed=dict(failures),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
