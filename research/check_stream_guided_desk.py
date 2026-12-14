"""Compare a live CPU browser visit with the assessed replies, then change one drawing."""

from __future__ import annotations

from hashlib import sha256
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from playwright.sync_api import sync_playwright

from radial.stream_guided_desk import CHECK, RESULT, verify
from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import dumps
from radial.stream_local_words import realize
from radial.stream_visible import Visible
from research import check_stream_title_desk as browser
from research import grade_stream_article_signal as grade
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

RUN = grade.run
URL = browser.BASE + "/?mode=reference&writer=guided"
FOLDER = RUN.PRIVATE / "browser"
OUT = grade.RESULT.parent / "browser.json"
SCRIPT = "research/check_stream_guided_desk.py"
FILES = [
    *browser.INGRESS,
    SCRIPT,
    "research/check_stream_title_desk.py",
    "radial/stream_guided_desk.py",
    "radial/stream_article_signal.py",
    "radial/stream_shared_editor.py",
    "radial/stream_dispatch.py",
]


def sample(joint):
    result = read(grade.RESULT)
    release, sources, traces, route = RUN.verify(result["freeze"])
    assert release["fit"] == result["fit"]
    chosen = {}
    refs = {}
    for pack in RUN.PACKS:
        book = result["replay"][pack]
        refs[pack] = {
            r["id"]: r
            for r in load_rows(grade.LOCAL / (pack + ".jsonl.gz"), book["ledger"])
            if r["phase"] == "reply"
        }
    for row in load_rows(grade.LOCAL / "ledger.jsonl.gz", result["grades"]):
        if row["selection"] != "consult" or row["cohort"] not in ("fresh", "history"):
            continue
        pack = "original" if row["cohort"] == "history" else "fresh"
        idx = row["reply"]
        decision = route[pack][idx]
        changed = decision["initial"] != decision["selected"]
        tag = (pack, row["language"], changed, row["grade"]["main"])
        # First member of each available combination in the archived scoring order.
        chosen.setdefault(tag, (decision, refs[pack][idx], traces[pack][2][idx]))
    assert all(
        any(k[:3] == (p, j, s) for k in chosen) for p in RUN.PACKS for j in (0, 1) for s in (False, True)
    )
    for (pack, language, changed, ok), (decision, r, steps) in chosen.items():
        query = sources[pack][0][decision["index"]]
        glyphs = RUN.old.restored(joint, pack, query)
        assert decision["source"] == glyphs.fingerprint and steps["id"] == r["id"] == decision["id"]
        yield (
            dict(
                pack=pack,
                language=language,
                changed=changed,
                complete=ok,
                index=decision["index"],
                reply=decision["id"],
            ),
            glyphs.project(),
            decision,
            r,
            steps,
        )


def inspect(joint, reply):
    assert reply["author"] == "guided"
    trace = reply["trace"]
    for k in ("lookup_route", "dispatch"):
        route = trace[k]
        assert max(route["probabilities"], key=route["probabilities"].get) == route["selected"]
    assert trace["drawing_count"] == (len(trace["illustrations"]) if trace["found"] else None)
    actual, digest = browser.original(joint, reply["output"])
    bank = Folio(())
    if reply.get("article"):
        page, _ = browser.original(joint, reply["article"])
        assert trace["drawing_layer"]["current"] == page.fingerprint
        assert [g.digest for g in page.cells] == [k["image"] for k in trace["illustrations"]]
        bank = page.take([v["references"][0] for v in trace["images"]])
        for image, g in zip(trace["images"], bank.cells, strict=True):
            assert image["sha"] == g.digest and all(
                g.digest == page.cells[j].digest for j in image["references"]
            )
    else:
        assert not trace["images"] and not trace["illustrations"]
    steps = [s["action"] for s in trace["steps"]]
    check = realize(joint, bank, steps)
    assert check.raw == reply["raw"] and check.stop == reply["status"]
    if "canonical_output" in reply:
        assert check.visual.fingerprint == reply["canonical_output"]
        out = Visible.load(joint).eyes.display(joint, check.visual)
        assert out.strip_labels() == actual.strip_labels()
        digest = sha256(dumps(joint.encode(check.visual))).hexdigest()
    else:
        assert check.visual.strip_labels() == actual.strip_labels()
    inventory = {g.digest for g in bank.cells}
    selected = [bank.cells[j].digest for j in check.addresses]
    assert selected == [s["sha"] for s in trace["selections"]]
    assert selected == [g.digest for g in actual.cells if g.digest in inventory]
    return dict(
        raw=check.raw, stop=check.stop, pixels=check.visual.fingerprint, images=selected, packet=digest
    ), steps


def change(pg, joint, before, index, whole):
    pos = before["trace"]["selections"][0]["references"][0]
    pg.locator("#articleEdit").click()
    pg.locator("#editor").wait_for(state="visible")
    if pos:
        pg.locator("#editStrip button").nth(pos).click()
        pg.wait_for_function(
            "i=>document.getElementById('editTitle').textContent.includes(' '+i+' /')", arg=pos + 1
        )
    raw, payload = browser.challenge(CHECK + "/changed/" + str(index))
    stamp = Glyph.from_image(raw).digest
    pg.locator("#art").set_input_files(payload)
    pg.locator("#askEdited:visible:enabled").wait_for()
    trial, elapsed = browser.invoke(pg, whole, "changed-" + str(index), "#askEdited")
    pg.locator("#changedDrawings").wait_for(state="visible")
    result, _ = inspect(joint, trial)
    old = before["trace"]
    t = trial["trace"]
    assert all(t[k] == old[k] for k in ("lookup_route", "call", "dispatch", "drawing_count", "key"))
    marks = t["drawing_layer"]
    assert marks["changed"] == [pos] and marks["original"] == before["article"]["fingerprint"]
    for j, (a, b) in enumerate(zip(old["illustrations"], t["illustrations"], strict=True)):
        if pos == j:
            assert b["source"] == "user" and b["sha"] is None and b["stage"] is None
            assert b["image"] == stamp != a["image"]
            assert all(b["replaces"][k] == a[k] for k in ("source", "sha", "stage"))
        else:
            assert a == b
    copied = stamp in result["images"]
    if copied:
        visible, _ = browser.original(joint, trial["output"])
        assert any((g.width, g.height, g.rgba) == (75, 79, raw.tobytes()) for g in visible.cells)
    print("changed", index, pos, copied, flush=True)
    return dict(
        index=index,
        position=pos,
        before=marks["original"],
        after=marks["current"],
        new=stamp,
        output=result["packet"],
        copied=copied,
        timing=elapsed,
    )


def visit(pg, joint, path):
    errors = []
    pg.on("pageerror", lambda exc: errors.append(str(exc)[:160]))
    with pg.expect_response("**/api/model") as first:
        pg.goto(URL)
    assert first.value.json()["desk"]["extensions"]["consult_editor"] == CHECK
    pg.wait_for_function("document.getElementById('writer').value==='guided'")
    cases = []
    whole = []
    changes = []
    for record, query, decision, actual, expected in sample(joint):
        j = len(cases)
        pg.locator("#question").fill(query)
        reply, cost = browser.invoke(pg, whole, "original-" + str(j))
        values, actions = inspect(joint, reply)
        trace = reply["trace"]
        checks = {k: actual[k] == v for k, v in values.items()}
        checks.update(
            actions=actions == expected["actions"],
            initial=trace["lookup_route"]["selected"] == decision["initial"],
            queried=trace["lookup_route"]["source"] == decision["source"],
            final=trace["dispatch"]["selected"] == decision["selected"],
            images_count=trace["drawing_count"] == decision["count"],
        )
        print(
            j,
            record["pack"],
            record["index"],
            record["changed"],
            [k for k, x in checks.items() if not x],
            flush=True,
        )
        cases.append(
            record
            | dict(checks=checks, timing=cost, images=len(values["images"]), surface=values["packet"])
        )
        if record["complete"] and values["images"]:
            changes.append(change(pg, joint, reply, j, whole))
    assert len(cases) == 15
    pg.locator("#question").fill(browser.SAMPLE)
    reply, cost = browser.invoke(pg, whole, "sample")
    real, _ = inspect(joint, reply)
    assert not errors
    pg.locator("#resultNotice").scroll_into_view_if_needed()
    pg.screenshot(path=str(path / "example.png"))
    sample_info = dict(
        output=real["packet"],
        key=reply["trace"]["key"],
        status=reply["status"],
        pictures=len(real["images"]),
        timing=cost,
    )
    if real["images"]:
        changes.append(change(pg, joint, reply, "water", whole))
        pg.screenshot(path=str(path / "replacement.png"))
    assert not errors
    return dict(
        requests=len(whole),
        replies=cases,
        replacements=changes,
        copies=sum(r["copied"] for r in changes),
        all_equal=all(all(r["checks"].values()) for r in cases),
        sample=sample_info,
        ledger=save_rows(path / "events.jsonl.gz", whole),
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or FOLDER.exists():
        raise ValueError("Keep the initial checks")
    verify(pin)
    code = {s: sha(s) for s in FILES}
    joint = grade.base.docs.language()[1]
    with TemporaryDirectory(dir=RUN.PRIVATE) as tmp:
        path = Path(tmp)
        with sync_playwright() as p:
            ctx = p.chromium.connect_over_cdp("http://127.0.0.1:9478").new_context(
                viewport=dict(width=1380, height=945), accept_downloads=False
            )
            try:
                report = visit(ctx.new_page(), joint, path)
            finally:
                ctx.close()
        assert all(sha(s) == v for s, v in code.items())
        report.update(
            evaluation=pin,
            result=RESULT,
            code=code,
            screenshots={s.name: sha(s) for s in path.glob("*.png")},
            client=receipt(cg, t),
        )
        path.rename(FOLDER)
    write(OUT, report)
    print("terminal", sha(OUT), report["all_equal"], report["copies"], report["requests"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
