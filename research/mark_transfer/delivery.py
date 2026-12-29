"""Can the release read these pictures again, then return to the original writer?"""

from zipfile import ZipFile
from time import perf_counter
import json
import sys
import numpy as np
import torch

from equisymbol import glyph_page
from equisymbol.language import see
from equisymbol.document_eye import placed, specialist as desk
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as h, grade, write as w, fit
from .study import c, z, s
from .write import pages, session, runtime, m

PROTO = "6b987494ac101745dd739c994ad2f68794776244ce0ecb256d080018770d5b19"
FIXED = (
    "writer",
    "version",
    "limit",
    "budget",
    "grids",
    "page_positions",
    "question_positions",
    "prompt_positions",
    "view",
    "question",
    "signal",
)


def eligible(pin):
    audit = h.read("recount", pin)
    outcome = h.read("result", audit["result"])
    assert audit["verified"] and audit["decision"] == outcome["decision"]
    assert grade.decision(outcome["summary"], outcome["intervals"]) == audit["decision"]
    key = desk.eligible(outcome)
    return key, outcome


def create(pin, key, outcome, units, pack):
    seal = h.read("seal", outcome["seal"])
    release = h.read("fit", seal["fit"])
    for k in ("image", "field"):
        h.file(release, fit.save_path(k))
    assert len(units) == outcome["n"]
    interesting = {
        f"{a}-{b}": dict(
            lcs=dict(interval=outcome["intervals"][a + "-" + b]["lcs"]["interval"])
        )
        for a, b in grade.TESTS
        if a in ("image", "field")
    }
    content = json.dumps(
        dict(
            format=desk.FORMAT,
            selected=key,
            reader=pack,
            system=release["system"],
            weights=release["files"][fit.save_path(key)],
            budget=m.BUDGET,
            limit=m.LIMIT,
            fit=seal["fit"],
            recount=pin,
            report=dict(
                decision=outcome["decision"],
                intervals=interesting,
                summary={
                    k: dict(normalized=outcome["summary"][k]["normalized"])
                    for k in ("ink", "image", "field")
                },
            ),
        ),
        sort_keys=True,
        allow_nan=False,
    ).encode()
    path = h.W / desk.FILE
    if not path.exists():
        c.install(path, lambda stream: stream.write(content))
    c.check(path, c.digest(content))
    return c.digest(content)


def integrity(record, assets, expected):
    record = c.orjson.loads(c.orjson.dumps(record))
    checks = {k: record[k] == expected[k] for k in FIXED}
    checks["stop"] = record["answer"]["stop"] == expected["answer"]["stop"]
    checks["feedback"] = record["answer"]["feedback"] == expected["answer"]["feedback"]
    checks["valid"] = record["answer"]["valid"] == expected["answer"]["valid"]
    for k in w.CORE:
        checks[k] = record["files"][k] == expected["files"][k] == pages.sha(assets[k])
    return checks


def base(app, source, q, r):
    tic = perf_counter()
    answer = app.eye.ask(q, page=source)
    with desk.ink(app.writer) as writer:
        raw, assets = m.write(writer, m.from_reply(answer)).export()
    return integrity(raw, assets, r["arms"]["ink"]), perf_counter() - tic


def adapted(app, source, q, r, k):
    tic = perf_counter()
    out = app.ask(q, page=source, mode=desk.NAME)
    elapsed = perf_counter() - tic
    prefix = desk.NAME + "-"
    record = out.record["written"][desk.NAME]
    files = {x[len(prefix) :]: b for x, b in out.files.items() if x.startswith(prefix)}
    assert all(pages.sha(b) == out.record["sha256"][k] for k, b in out.files.items())
    verified = integrity(record, files, r["arms"][k])
    verified["source"] = (
        out.record["evidence"]["source"]["rgb"] == r["views"]["same"]["original"]
    )
    return verified, elapsed


def summary(results):
    latency = np.array([t for _, t in results], dtype=np.float64)
    assert np.isfinite(latency).all() and latency.size
    return dict(
        requests=len(results),
        passed=sum(all(x.values()) for x, t in results),
        verified={k: sum(x[k] for x, t in results) for k in results[0][0]},
        total_s=float(latency.sum()),
        median_s=float(np.median(latency)),
        p95_s=float(np.percentile(latency, 95)),
    )


def run(app, module, bank, items, rows, key):
    t = perf_counter()
    focused = desk.Session.attach(app, h.W, module)
    load = perf_counter() - t
    assert focused.lock is app.lock and app.writer is focused.writer
    assert focused.eye is app.eye
    checks = {}
    shots = [
        (h.previous.pixel(bank, x), pages.printed(x["binary"]), r)
        for x, r in zip(items[:16], rows[:16], strict=True)
    ]
    checks["before"] = [base(app, *shot) for shot in shots[:4]]
    checks["specialist"] = [adapted(focused, *shot, key) for shot in shots]
    checks["strips"] = [
        adapted(focused, p, Carrier.make(lexicon(), q.strip_labels()).payload, r, key)
        for p, q, r in shots[:2]
    ]
    p, q, r = shots[0]
    photo = pages.photo(p)
    message = placed.pack(see(glyph_page.scan(photo, glyph_page.public_detector())))
    image = placed.unpack(message).image
    assert pages.identity(image) == pages.identity(photo)
    checks["positioned"] = [adapted(focused, image, q, r, key)]
    checks["after"] = [base(app, *shot) for shot in shots[:4]]
    by_group = {k: summary(v) for k, v in checks.items()}
    return dict(
        groups=by_group,
        passed=all(x["passed"] == x["requests"] for x in by_group.values()),
        extra=focused.about["screenshot"],
        attach_s=load,
        total=sum(len(x) for x in checks.values()),
    )


def main(pin):
    t, b = h.start(
        "delivery",
        h.R / "delivery.py",
        h.A / "application.md",
        h.path("result"),
        h.path("recount"),
        h.path("fit"),
        "models/glyph-stream/visual-quotation/layout.safetensors",
        h.R / "grade.py",
        h.R / "write.py",
        *[
            "equisymbol/document_eye/" + s + ".py"
            for s in ("session", "placed", "specialist", "alignment")
        ],
        "equisymbol/glyph_page.py",
        "equisymbol/visible_reply.py",
        "equisymbol/language.py",
        "equisymbol/visual_dialogue/fragment_page.py",
        "equisymbol/visual_dialogue/layout.py",
        gpu=True,
    )
    c.check(h.A / "application.md", PROTO)
    key, outcome = eligible(pin)
    if key is None:
        h.publish("delivery", t, b, recount=pin, selected=None, enabled=False)
        return
    roster, items, records, _ = grade.originals(outcome["seal"])
    package = z.read("package", roster["package"])
    reader = package["files"][runtime.NAME]
    module = create(pin, key, outcome, items, reader)
    assert not torch.cuda.is_initialized()
    energy = s.energy()
    with session.open_reader(writer=True, pin=reader) as app, ZipFile(
        h.file(roster, h.PHOTOS)
    ) as bank:
        ready = perf_counter() - t[0]
        case = run(app, module, bank, items, records, key)
        measured = s.measure(energy)
        peak = torch.cuda.max_memory_allocated()
    h.publish(
        "delivery",
        t,
        b,
        recount=pin,
        selected=key,
        enabled=case["passed"],
        details=case,
        manifest=module,
        peak_bytes=peak,
        ready_s=ready,
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
