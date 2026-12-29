"""Run the ordinary user entry point on previously enrolled picture requests."""

import json
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import torch

from equisymbol.document_eye import conversation, pages, session, runtime
from equisymbol.visual_dialogue import ink
from research.document_eye import package
from research.reading_shelf.study import timing
from research.reading_paths.write import COMPANION
from . import study as t
from .study import c, z

STAGE = "responses"
LIMIT = 64
FILES = (
    t.R / "emit.py",
    t.S / "session.py",
    "research/reading_paths/write.py",
    "research/reading_shelf/study.py",
    z.path("package"),
    *COMPANION,
    *package.contract(),
    "equisymbol/visual_dialogue/reading_notebook.py",
    "equisymbol/visual_dialogue/sightline_session.py",
    "equisymbol/visual_dialogue/open_sheet.py",
    "equisymbol/visual_dialogue/reading.py",
    "equisymbol/visual_dialogue/ink.py",
    "equisymbol/visual_dialogue/fragment_page.py",
    "equisymbol/visual_dialogue/prompt.py",
    "equisymbol/glyph_page.py",
    "equisymbol/ilm_memory.py",
    "equisymbol/coupled.py",
    "equisymbol/study_reader.py",
)


def picture(bank, key):
    blob = bank.read(key + ".png")
    im = ink.photo(blob)
    assert ink.visual_hash(im) == key
    return blob, pages.identity(im)


def task(bank, h, other):
    doc, source = picture(bank, h["page"])
    alt, donor = picture(bank, other["page"])
    asks = [picture(bank, q["question"]) for q in h["questions"]]
    assert h["domain"] == other["domain"] and source != donor and len(asks) == 4
    return dict(
        intact=(doc, source), exchanged=(alt, donor), single=(doc, source)
    ), asks


def records(fd, conversation, bank, story, other, bindings):
    pageset, asks = task(bank, story, other)
    rejected = False
    conversation.reset()
    if not story["index"]:
        try:
            conversation.ask(asks[1][0], follow=True, limit=LIMIT, show_inputs=False)
        except ValueError as err:
            assert "follow-up" in str(err)
            rejected = True
        assert rejected
    cards = {}
    with ZipFile(fd, "w") as zf:
        for branch in t.BRANCHES:
            conversation.reset()
            page, h = pageset[branch]
            for j, (request, w) in enumerate(asks):
                if branch == "single" and j == 0:
                    continue
                continuation = branch != "single" and j > 0
                key = f"{branch}/{j}"
                if continuation and not conversation.ready:
                    cards[key] = None
                    continue
                try:
                    out = conversation.ask(
                        request,
                        page=None if continuation else page,
                        follow=continuation,
                        limit=LIMIT,
                        show_inputs=False,
                    )
                except ValueError as err:
                    if "conversation is full" not in str(err):
                        raise
                    conversation.reset()
                    cards[key] = None
                    continue
                meta = out.record
                assert (
                    meta["route"] == "vision"
                    and meta["question"]["rgb"] == w
                    and meta["page"]["rgb"] == h
                )
                assert (
                    meta["ready"] == conversation.ready
                    and meta["follow"] == continuation
                )
                assert meta["number"] == (j + 1 if continuation else 1)
                cards[key] = meta
                for name, item in out.files.items():
                    zf.writestr(ZipInfo(key + "/" + name), item)
        conversation.reset()
        assert not conversation.ready
        info = dict(
            ordinal=story["ordinal"],
            id=story["id"],
            donor=other["id"],
            rejected=rejected,
            invocation=c.cost(c.timeline())["invocation"],
            results=cards,
            bindings=bindings,
        )
        zf.writestr(
            ZipInfo("records.json"),
            json.dumps(info, sort_keys=True, allow_nan=False).encode(),
        )


def record(bank, story, other, bindings):
    data = json.loads(bank.read("records.json"))
    assert (
        data["ordinal"] == story["ordinal"]
        and data["id"] == story["id"]
        and data["donor"] == other["id"]
    )
    assert data["bindings"] == bindings and data["rejected"] == (story["index"] == 0)
    assert set(data["results"]) == {
        f"{a}/{j}" for a in t.BRANCHES for j in range(4) if (a, j) != ("single", 0)
    }
    return data


def main(package_pin):
    start, bind = t.begin(STAGE, *FILES, gpu=True)
    spec = z.read("package", package_pin)
    stories, archive, changed = t.panel()
    store = t.W / "outputs"
    store.mkdir(mode=0o700, exist_ok=True)
    assert (
        not store.is_symlink()
        and not store.stat().st_mode & 0o077
        and not torch.cuda.is_initialized()
    )
    before = z.s.energy()
    first = perf_counter()
    paths = {}
    calls = []
    resumed = 0
    owners = set()
    with session.open_reader(
        writer=True, pin=spec["files"][runtime.NAME]
    ) as net, ZipFile(archive) as bank:
        book = conversation.Conversation(net)
        about = net.about
        ready = perf_counter()
        for j, story in enumerate(stories):
            other = stories[changed[j]]
            name = t.name(j)
            where = t.W / name
            if not where.exists():
                c.install(where, lambda fd: records(fd, book, bank, story, other, bind))
            else:
                resumed += 1
            paths[name] = c.sha(where)
            with ZipFile(where) as src:
                item = record(src, story, other, bind)
            owners.add(item["invocation"])
            calls.extend(x for x in item["results"].values() if x is not None)
            if (j + 1) % 4 == 0 or not j:
                print(
                    "stories",
                    j + 1,
                    "physical",
                    len(calls),
                    round(perf_counter() - ready, 1),
                    flush=True,
                )
        measured = z.s.measure(before)
    t.issue(
        STAGE,
        start,
        bind,
        panel=t.PANEL,
        package=package_pin,
        files=paths,
        model=about,
        resumed=resumed,
        owners=len(owners),
        restore_s=ready - first,
        elapsed_s=perf_counter() - first,
        physical=len(calls),
        missing=1100 - len(calls),
        logical=1200,
        shared=100,
        measured=measured,
        reply=timing(calls),
        peak_history=max(r["storage"]["bytes"] for r in calls),
        total_positions=sum(r["positions"] for r in calls),
        reused_positions=sum(r["reused"] for r in calls),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
