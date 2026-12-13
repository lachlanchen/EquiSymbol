"""Reproduce the browser's visual selections from public entry points, retaining source privacy."""

from __future__ import annotations
from base64 import b64decode
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import subprocess
from PIL import Image
from playwright.sync_api import sync_playwright, expect

from radial.stream_edges import Edges
from radial.stream_folio import Glyph, Folio
from radial.stream_exchange import loads, dumps
from research import compare_stream_interval_mass as study
from research import read_stream_paper_questions as pages
from research import check_stream_paper_answers as audit
from research import check_stream_drawing_desk as ui
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

trial = study.grade.trial
cases = trial.cases
PRINTED = Path("evidence/stream-v1/visible-law/return/returned.png")
SIGN = "fe2cbc366693f48491e86f9a053905d97c02880de80f79f60cc29ebbd4cd9a00"
PUBLIC = cases.panel.OUT / "browser.json"
PRIVATE = cases.panel.HERE / "desktop"
ROOT = PUBLIC.parent


def inputs(joint, comparison, check):
    if sha(study.OUT) != comparison or sha(audit.OUT) != check:
        raise ValueError("Both held comparisons must be closed")
    metrics = read(study.OUT)
    frozen = metrics["freeze"]
    assert (
        sha(study.audit.REPORT) == metrics["verification"]
        and sha(study.grade.OUT) == metrics["original"]
    )
    docs, rows = trial.verify(frozen)
    groups = study.exhaustive.verified(frozen, metrics["pooled"], metrics["exhaustive"])
    weights = read(trial.FREEZE)["fits"]["joint"]
    continuous = read(audit.OUT)["freeze"]
    scans = pages.verify(continuous)
    scanfile = read(pages.OUT)
    assert scanfile["fit"] == weights and sha(PRINTED) == SIGN
    lookup = {(d["document"], d["view"], d["pair"]): d for d in docs if not d["title"]}
    selected = {}
    for record in cases.panel.inputs(cases.data.SOURCES):
        if record["track"] == cases.panel.FRESH:
            selected.setdefault(record["language"], record)
    assert set(selected) == {"en", "zh"}

    def packet(doc):
        return rows[doc["index"]]["arms"]["joint"]

    trials = []
    with ZipFile(pages.sources.PAGES / "images.zip") as compressed:
        for language in ("en", "zh"):
            article = selected[language]
            i = article["index"]
            scan = next(x for x in scans if x["id"] == i and x["edition"] == "clean")
            image = compressed.read(scan["image"])
            assert sha256(image).hexdigest() == scan["image"]
            for j, q in enumerate(article["questions"]):
                for condition in ("typed", "mixed", "print"):
                    task = lookup[i, condition, j]
                    pair = cases.case(joint, task)
                    x, y = (
                        (article["context"], q)
                        if condition == "typed"
                        else (
                            (cases.FOLDER / task["source"]).read_bytes(),
                            (cases.FOLDER / task["question"]).read_bytes(),
                        )
                    )
                    if condition == "typed":
                        assert pair[0].project() == y and pair[1].project() == x
                    trials.append((language, j, condition, x, y, False, packet(task)))
                    if condition == "typed" and not j:
                        trials.append(
                            (language, j, condition, x, y, True, groups[task["index"]]["reply"])
                        )
                record = scan["questions"][j]["original"]
                trials.append(
                    (language, j, "camera", image, q, False, record.get("reply") if record else None)
                )
    title = next(x for x in docs if x["title"])
    subject = cases.case(joint, title)[0].project()
    trials.append(("subject", 0, "typed", None, subject, False, packet(title)))
    return weights, trials


def cli(directory, stamp, query, passage, mode, pooled):
    args = ["--arm", "joint", "--receipt", stamp, "--out", str(directory / "cli")]
    for role, data in (("question", query), ("document", passage)):
        if data is None:
            args.append("--title")
        elif isinstance(data, str):
            # Use files so benchmark wording is absent from the process list.
            path = directory / (role + ".txt")
            path.write_text(data, encoding="utf8")
            args.extend(["--" + role + "-file", str(path)])
        else:
            ending = ".png" if role == "document" and mode == "camera" else ".eqg"
            path = directory / (role + ending)
            path.write_bytes(data)
            args.extend(["--" + role + "-file", str(path)])
    if pooled:
        args.append("--pool")
    t = perf_counter()
    run = subprocess.run(
        [sys.executable, "-m", "radial.stream_visual_answer", *args],
        text=False,
        timeout=120,
        capture_output=True,
    )
    if run.returncode:
        (directory / "stderr").write_bytes(run.stderr)
        raise RuntimeError("Command failed. See private log")
    return perf_counter() - t


def send(pg, passage, question, mode, pooled):
    pg.goto(ui.URL + "/?mode=passage")
    expect(pg.locator("#route")).to_have_value("passage")
    expect(pg.locator("#intervalPanel")).to_be_hidden()
    if passage is not None:
        if isinstance(passage, str):
            pg.locator("#passageText").fill(passage)
        else:
            file = "page.png" if mode == "camera" else "page.eqg"
            preview = ui.upload(pg, "file", file, passage)
            assert preview["event"] == "surface"
            expect(pg.locator("#file")).to_be_enabled()
    if isinstance(question, str):
        pg.locator("#question").fill(question)
    else:
        pg.locator("#qfile").set_input_files(
            dict(name="question.eqg", mimeType="application/octet-stream", buffer=question)
        )
        expect(pg.locator("#qfileName")).to_be_visible()
    pg.locator("#pool").set_checked(pooled)
    expect(pg.locator("#submit")).to_be_enabled()
    source, response = ui.answer(pg)
    expect(pg.locator("#intervalPanel")).to_be_visible()
    assert response["choice"] == "passage" and response["status"] == "edge"
    trace = response["trace"]
    assert (trace["group"] is not None) == pooled
    assert trace["route"] == ("subject" if passage is None else "passage")
    assert trace["source"] == source["fingerprint"]
    expect(pg.locator("#intervalStrip .selected")).to_have_count(trace["selection"]["cells"])
    for width in (1260, 390):
        pg.set_viewport_size({"width": width, "height": 850})
        assert pg.evaluate("document.body.scrollWidth <= innerWidth"), width
    pg.set_viewport_size({"width": 1260, "height": 850})
    assert ui.download(pg, "inputFile", "input.eqg") == ui.eqg(source)
    assert ui.download(pg, "outFile", "answer.eqg") == ui.eqg(response["output"])
    pg.locator("#pool").set_checked(not pooled)
    expect(pg.locator("#intervalPanel")).to_be_hidden()
    expect(pg.locator("#outFile")).to_be_hidden()
    return source, response


def compare(native, replay):
    if not replay:
        return None
    return {
        k: replay[k] == native[k]
        for k in ("source", "left", "right", "surface", "sha256", "anonymous", "stop")
    }


def inspect(joint, source, response):
    a = ui.eqg(source)
    b = ui.eqg(response["output"])
    info = response["trace"]
    r = info["selection"]
    span = b64decode(info["code"], validate=True)
    selection, errors = Edges.receive(span)
    assert not any(errors) and selection.pack() == span and sha256(span).hexdigest() == r["coordinate"]
    paper = joint.read(loads(a, joint)).cells
    result = joint.read(loads(b, joint)).cells
    assert paper.fingerprint == source["fingerprint"] == r["source"]
    assert result.fingerprint == r["sha256"] == response["output"]["fingerprint"]
    assert (
        selection.left == r["left"]
        and selection.length == r["cells"] == len(result) == r["right"] - r["left"]
    )
    part = paper.cells[r["left"] : r["right"]]
    for before, returned in zip(part, result.cells, strict=True):
        if (
            before.rgba != returned.rgba
            or before.width != returned.width
            or before.height != returned.height
        ):
            raise ValueError("returned pixels are not a crop of the indicated address")
    assert (
        result.project() == r["projection"]
        and [k for k, g in enumerate(result.cells) if g.text is None] == r["anonymous"]
    )
    assert r["surface"] == sha256(b).hexdigest() and r["stop"] == "edge"
    return paper, result


def exercise(pg, folder, seq, weights, joint, trial):
    lang, j, view, doc, q, pool, expected = trial
    work = folder / f"{seq:02d}"
    work.mkdir()
    begin = perf_counter()
    source, response = send(pg, doc, q, view, pool)
    sec = perf_counter() - begin
    paper, result = inspect(joint, source, response)
    t = response["trace"]
    r = t["selection"]
    print("native", seq, lang, j, view, r["cells"], flush=True)
    (work / "page.eqg").write_bytes(ui.eqg(source))
    (work / "answer.eqg").write_bytes(ui.eqg(response["output"]))
    if isinstance(doc, bytes) and view != "camera":
        assert doc == ui.eqg(source)
    if isinstance(doc, str):
        assert paper.project() == doc
    if doc is None:
        assert paper.project() == q
    duration = cli(work, weights, q, doc, view, pool)
    ref = read(work / "cli/details.json")
    vs = compare(r, ref)
    gpu = compare(r, expected)
    assert r["arm"] == ref["arm"]
    # Compare the public command with each browser output. Disclose numerical or capture drift.
    matches = all(vs.values())
    if matches:
        assert (work / "cli/answer.eqg").read_bytes() == ui.eqg(response["output"])
        assert (work / "cli/interval.bin").read_bytes() == b64decode(t["code"])
    if pool and matches:
        assert read(work / "cli/pooling.json") == t["group"]
    if view != "camera":
        assert vs["source"]
        if expected:
            assert gpu["source"]
    if view == "print":
        assert all(m.text is None for m in paper.cells)
    if view == "change":
        assert expected is None
    return (
        dict(
            ordinal=seq,
            language=lang,
            pair=j,
            view=view,
            pooled=pool,
            command=vs,
            frozen=gpu,
            browser_seconds=sec,
            server_seconds=response["total"],
            cli_seconds=duration,
            score=r["probability"],
            reference_score=ref["probability"],
            cells=len(paper),
            left=r["left"],
            right=r["right"],
            answer_cells=len(result),
            anonymous=len(r["anonymous"]),
            address=r["coordinate"],
            surface=r["surface"],
            ink=r["sha256"],
            source=paper.fingerprint,
            query=t["question"],
            unencoded_in_source=sum(m.text is None for m in paper.cells),
            natural_end=r["stop"],
        ),
        paper,
        result,
    )


def check_pages(pg, folder, weights, joint, trials):
    rows = []
    for item in trials:
        current, paper, _ = exercise(pg, folder, len(rows), weights, joint, item)
        rows.append(current)
        lang, j, mode, _, q, pool, _ = item
        if j or pool or lang == "subject":
            continue
        if mode == "camera":
            again = dumps(joint.encode(paper))
            first = current
            z, _, _ = exercise(
                pg, folder, len(rows), weights, joint, (lang, j, "cut", again, q, False, None)
            )
            for name in ("source", "query", "address", "ink", "surface"):
                assert z[name] == first[name], name
            rows.append(z)
        if mode == "typed":
            x = current["left"]
            with Image.open(PRINTED) as im:
                glyph = Glyph.from_image(im.convert("RGBA"))
            assert joint.known(glyph) is None
            new = Folio((*paper.cells[:x], glyph, *paper.cells[x + 1 :]))
            assert new.fingerprint != paper.fingerprint
            modified = dumps(joint.encode(new))
            alt, actual, result = exercise(
                pg, folder, len(rows), weights, joint, (lang, j, "change", modified, q, False, None)
            )
            assert actual.fingerprint == new.fingerprint and actual.cells[x].text is None
            hit = alt["left"] <= x < alt["right"]
            if hit:
                assert result.cells[x - alt["left"]].digest == glyph.digest
            alt["replacement"] = dict(
                png=SIGN, address=x, preserved=hit, same_selection=alt["address"] == current["address"]
            )
            rows.append(alt)
    return rows


def main(comparison, check):
    start = perf_counter()
    group = cpu()
    if not __debug__ or PRIVATE.exists() or PUBLIC.exists():
        raise ValueError("existing trial")
    joint = ui.native()
    weights, trials = inputs(joint, comparison, check)
    assert len(trials) == 19
    with TemporaryDirectory(dir=PRIVATE.parent) as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(accept_downloads=False, viewport={"width": 1260, "height": 850})
        page = context.new_page()
        errors = []
        try:
            page.set_default_timeout(80000)
            page.add_init_script(ui.HOOK)
            page.on("pageerror", lambda e: errors.append(type(e).__name__))
            info = page.request.get(ui.URL + "/api/model").json()["desk"]["extensions"]["passage"]
            assert info["fit"] == weights and info["arm"] == "joint"
            rows = check_pages(page, folder, weights, joint, trials)
            assert not errors and len(rows) == 23
        finally:
            context.close()
        folder.rename(PRIVATE)
    paths = [
        "radial/" + v
        for v in (
            "stream_desk.py",
            "stream_interval_desk.py",
            "stream_visual_answer.py",
            "stream_selection_input.py",
            "stream_selection_base.py",
            "stream_edges.py",
            "desk/desk.js",
            "desk/index.html",
        )
    ]
    baseline = [k for k in rows if k["frozen"]]
    write(
        PUBLIC,
        dict(
            comparison=comparison,
            pages=check,
            weights=weights,
            plan=sha(ROOT / "interface.md"),
            model=info,
            script=sha(__file__),
            files={k: sha(k) for k in paths},
            observations=rows,
            tested=len(rows),
            commands_matched=sum(all(z["command"].values()) for z in rows),
            frozen=len(baseline),
            frozen_matched=sum(all(z["frozen"].values()) for z in baseline),
            answers=sum(z["answer_cells"] for z in rows),
            anonymous=sum(z["anonymous"] for z in rows),
            cost=receipt(group, start),
        ),
    )
    print(sha(PUBLIC), len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
