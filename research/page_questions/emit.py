"""Record only the changed public conversations. Never assume that an answer stopped."""

import json
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import torch
from equisymbol.document_eye import page_dialogue, session, runtime
from equisymbol.visual_dialogue import prompt, sightline_session as speech
from research.reading_conversation import emit as previous
from research.reading_shelf.study import timing
from . import study as s
from .study import c, z, first

FILES = (
    *previous.FILES,
    first.path("responses"),
    s.R / "emit.py",
    s.A / "kernel.json",
    "research/formal/TranscriptBudget.lean",
    "equisymbol/visual_dialogue/reading_field.py",
)
LIMIT = 64


def geometry(tokenizer):
    ids = prompt.script(tokenizer, [None, prompt.SINGLE], [1])
    newline = tokenizer.encode("\n", add_special_tokens=False)
    fixed = len(ids) - 1 + len(newline)
    assert prompt.MAX_PREFIX == 3072 and prompt.ASK == 384 and speech.CAPACITY == 6144
    assert 0 < fixed <= 32
    assert 3072 + LIMIT + 6 * (prompt.ASK + fixed + LIMIT) <= speech.CAPACITY
    return dict(
        roles=len(ids) - 1,
        newline=len(newline),
        fixed=fixed,
        visual=prompt.ASK,
        capacity=speech.CAPACITY,
        reply=LIMIT,
        upper_four=3072 + LIMIT + 3 * (prompt.ASK + fixed + LIMIT),
    )


def read_story(fd, reader, pictures, story, donor, bind):
    images, questions = previous.task(pictures, story, donor)
    reader.reset()
    refusal = not story["index"]
    if refusal:
        try:
            reader.ask(questions[1][0], follow=True, limit=LIMIT, show_inputs=False)
        except ValueError as err:
            assert "follow-up" in str(err)
        else:
            raise ArithmeticError("Continuation accepted after reset")
    rows = {}
    with ZipFile(fd, "w") as out:
        for arm in s.BRANCHES:
            reader.reset()
            source = images[arm][0]
            for j, (q, _) in enumerate(questions):
                key = f"{arm}/{j}"
                if j and not reader.ready:
                    rows[key] = dict(failure="no_history")
                    continue
                try:
                    result = reader.ask(
                        q,
                        page=None if j else source,
                        follow=bool(j),
                        limit=LIMIT,
                        show_inputs=False,
                    )
                except ValueError as err:
                    if "conversation is full" not in str(err):
                        raise
                    reader.reset()
                    rows[key] = dict(failure="capacity")
                    continue
                rows[key] = result.record
                for name, data in result.files.items():
                    out.writestr(ZipInfo(key + "/" + name), data)
        reader.reset()
        assert not reader.ready and len(rows) == 8
        record = dict(
            index=story["ordinal"],
            identifier=story["id"],
            donor=donor["id"],
            refusal=refusal,
            bindings=bind,
            results=rows,
            owner=c.cost(c.timeline())["invocation"],
        )
        out.writestr(
            ZipInfo("data.json"),
            json.dumps(record, sort_keys=True, allow_nan=False).encode(),
        )


def record(f, story, donor, bind):
    v = json.loads(f.read("data.json"))
    assert (v["index"], v["identifier"], v["donor"]) == (
        story["ordinal"],
        story["id"],
        donor["id"],
    )
    assert v["refusal"] == (not story["index"]) and v["bindings"] == bind
    assert set(v["results"]) == {f"{k}/{j}" for k in s.BRANCHES for j in range(4)}
    return v


def main(baseline):
    stage = "responses"
    start, bind = s.begin(stage, *FILES, gpu=True)
    control = first.read("responses", baseline)
    assert control["panel"] == first.PANEL
    spec = z.read("package", control["package"])
    stories, archive, changed = first.panel()
    store = s.W / "outputs"
    store.mkdir(mode=0o700, exist_ok=True)
    assert not store.is_symlink() and not store.stat().st_mode & 0o077
    assert not torch.cuda.is_initialized()
    before = z.s.energy()
    first_clock = perf_counter()
    files, owners, calls = {}, set(), []
    resumed = 0
    with session.open_reader(
        writer=True, pin=spec["files"][runtime.NAME]
    ) as net, ZipFile(archive) as bank:
        talk = page_dialogue.Conversation(net)
        model = net.about
        assert model == control["model"]
        geometry_record = geometry(talk.notebook.reader.proc.tokenizer)
        ready = perf_counter()
        for i, story in enumerate(stories):
            donor = stories[changed[i]]
            name = s.name(i)
            path = s.W / name
            if not path.exists():
                c.install(
                    path, lambda fd: read_story(fd, talk, bank, story, donor, bind)
                )
            else:
                resumed += 1
            files[name] = c.sha(path)
            with ZipFile(path) as stream:
                line = record(stream, story, donor, bind)
            owners.add(line["owner"])
            calls.extend(r for r in line["results"].values() if "failure" not in r)
            if not i or (i + 1) % 4 == 0:
                print(
                    "stories",
                    i + 1,
                    "sent",
                    len(calls),
                    round(perf_counter() - ready, 1),
                    flush=True,
                )
        measured = z.s.measure(before)
    assert measured["allocated"] < 23 << 30
    s.issue(
        stage,
        start,
        bind,
        baseline=baseline,
        model=model,
        files=files,
        owners=len(owners),
        resumed=resumed,
        restore_s=ready - first_clock,
        seconds=perf_counter() - first_clock,
        geometry=geometry_record,
        logical=800,
        sent=len(calls),
        reply=timing(calls),
        board=measured,
        peak_history=max(v["storage"]["bytes"] for v in calls),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
