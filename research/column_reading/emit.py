"""Process one request at a time. No access to the scoring table."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo

import torch

from equisymbol.answer_runs import desk
from equisymbol.phrase_ink import desk as base
from . import observe, study as s
from .study import c

OUTPUTS = "responses.jsonl.gz"
PIXELS = "packets.zip"
READERS = ("page", "small")


def action(table, key):
    blob = table.read(key + ".eqr")
    assert c.digest(blob) == key
    return blob


def respond(instance, reader, mode, src, question, save):
    if not src:
        return dict(status="missing")
    try:
        result = instance.submit(src, "answer", question, reader=reader)
    except ValueError as exc:
        if reader == "page" and not str(exc).startswith(
            ("A field has no", "Too many visual groups")
        ):
            raise
        return dict(status="error", error=str(exc)[:120])
    tr = result.report
    assert tr["input_sha256"] == c.digest(src) and tr["question_sha256"] == c.digest(
        question
    )
    assert tr["method"] == reader
    out = result.reply
    witness = result.citation if reader == "page" else out
    draft = out.text if out else ""
    outcome = dict(
        text=draft,
        trace=tr,
        packet=save(out),
        citation=save(witness),
        bounds=tr.get("bounds"),
    )
    if reader == "page":
        outcome.update(stop=tr["writing"]["stop"], status=tr["status"])
    else:
        assert out and "supported" in tr
        outcome.update(stop="span", status="answer", accepted=bool(tr["supported"]))
    return outcome


def main(pin, audit):
    from equisymbol.answer_runs import release
    from research.answer_runs import browser

    t, b = s.begin(
        "outputs",
        *observe.CODE,
        s.R / "emit.py",
        c.check(s.path("observations"), pin),
        c.check(s.question.path("browser"), audit),
        *(s.question.E / k for k in browser.BODY),
        "equisymbol/phrase_ink/desk.py",
        gpu=True,
    )
    seen = s.read("observations", pin)
    identity = s.question.read("browser", audit)
    assert identity["parameters"] == release.READING
    board = s.question.earlier.energy.energy()
    started = perf_counter()
    log = []
    tally = Counter()
    payload = set()
    with base.session() as engine:
        unit = desk.Desk(engine)
        assert unit.reader.patch == seen["patch"]
        torch.cuda.synchronize()
        setup = perf_counter() - started
        print("loaded", round(setup, 3), flush=True)

        def process(fp):
            with ZipFile(s.file(seen, observe.PHOTOS)) as src, ZipFile(fp, "w") as dst:

                def save(output):
                    if output is None:
                        return None
                    key = c.digest(output.eqr)
                    if key not in payload:
                        dst.writestr(ZipInfo(key + ".eqr"), output.eqr)
                        payload.add(key)
                    return key

                for row in s.rows(seen, observe.RECORDS):
                    for mode in observe.modes():
                        meta = row["views"][mode]
                        page = None if meta["error"] else action(src, meta["sha"])
                        for i, q in enumerate(row["q"]):
                            question = action(src, q)
                            for reader in READERS:
                                a = respond(unit, reader, mode, page, question, save)
                                tally[reader + "_" + a["status"]] += 1
                                log.append(
                                    dict(
                                        id=row["id"],
                                        mode=mode,
                                        index=i,
                                        reader=reader,
                                        page=meta.get("sha"),
                                        q=q,
                                        reply=a,
                                    )
                                )
                    print(
                        row["id"],
                        len(log),
                        round(perf_counter() - started, 1),
                        flush=True,
                    )

        files = {PIXELS: c.install(s.W / PIXELS, process)}
        torch.cuda.synchronize()
    files[OUTPUTS] = c.rows(s.W / OUTPUTS, log)
    assert len(log) == sum(tally.values()) and len(
        {(a["id"], a["index"], a["mode"], a["reader"]) for a in log}
    ) == len(log)
    print(tally, flush=True)
    s.finish(
        "outputs",
        t,
        b,
        board=board,
        observations=pin,
        browser=audit,
        parameters=release.READING,
        restore_s=setup,
        files=files,
        total=len(log),
        counts=dict(tally),
        packets=len(payload),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
