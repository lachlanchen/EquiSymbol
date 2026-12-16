"""Transport the two-update private writer back into the original browser shell.

Usage: python -m research.ilm_model.return_ink INSTALL BROWSER DRAFTS
All three arguments are external SHA-256 digests. Run with one CPU.
"""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

from playwright.sync_api import sync_playwright
import torch

from equisymbol import revise
from equisymbol.draft import Draft, History
from equisymbol.model import Model
from research.ilm_model import delivery as d
from research.glyph_law.student.browser import verification as v
from research.glyph_law.student.browser.drafts import transport as t

PLAN = "033624c9c713bf0cd5dbefa7075aaead40f46dc1fbc597f74dc00a1feabc1014"
HERE = d.PUBLIC / "return"
PRIVATE = d.LOCAL / "return"
MODE = r"""
import site,os,sys,runpy
from pathlib import Path
sys.path[:0]=[os.path.abspath('package'),site.getusersitepackages()]
os.environ["PATH"]="/nonexistent"
import equisymbol.revise as api
assert Path(api.__file__).resolve()==Path.cwd()/"package/equisymbol/revise.py"
assert not ("radial" in sys.modules or "research" in sys.modules)
api.main()
"""
CAP = 32
TRANSFER = t.TRANSFER.replace("maximum:16", "maximum:32")
assert "maximum:32" in TRANSFER and "maximum:16" not in TRANSFER


def install(test, root):
    spec = test["inventory"]
    wheel = d.LOCAL / spec["filename"]
    assert d.sha(wheel) == spec["digest"]
    folder = root / "package"
    d.old.invoke(
        [
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
            "--no-compile",
            "--target",
            str(folder),
            str(wheel.resolve()),
        ],
        root,
    )
    assert d.old.audit(wheel, folder)["digest"] == spec["digest"]


def pack(root, name, pin, path, signature):
    body, elapsed = d.old.invoke(
        [
            "-c",
            MODE,
            str(v.ART.resolve()),
            "--template-sha256",
            pin,
            "--weights",
            str(path.resolve()),
            "--sha256",
            signature,
            "--output",
            name,
        ],
        root,
    )
    log = json.loads(body)
    assert log == d.read(root / name / "receipt.json")
    file = root / name / "writer.html"
    assert log["html_sha256"] == d.sha(file) and log["model"]["sha256"] == signature
    assert log["template"] == pin
    scaffold, items = revise._read(file, log["html_sha256"])
    return file, scaffold, items, dict(report=log, seconds=elapsed)


@torch.inference_mode()
def predict(pen, question, prefix):
    out = pen.write(question, prefix=prefix, maximum=CAP, width=4096, cache=True, full=False)
    history = History(out.cells.strip_labels(), tuple(v.native.boundary(out.parts)["events"]))
    return v.physical(out), history, v.record.write(question, out)


def one(page, k, info, root, original, updated):
    target = root / f"page{k}.png"
    assert d.sha(target) == info["sha256"]
    full = Draft.load(target.read_bytes())
    given = full.through(info["start"])
    h = given.history
    q = v.native.Page.query(given.question, passage=given.source)
    parts = v.native.reenter(h.visual, h.boundaries)
    start = len(h.visual)
    ref = History(d.Folio(full.history.visual.cells[start:]), full.history.events[len(h.events) :])
    before, f, raw_before = predict(original, q, parts)
    after, g, raw_after = predict(updated, q, parts)
    wire = t.wire(given)
    request = given.png()
    result = page.evaluate(TRANSFER, dict(original=wire, png=t.encode(request)))
    assert result["received"] == wire and Draft.load(v.decode(result["packed"])) == given
    plain = v.output(result["old"])
    again = v.output(result["fresh"])
    assert plain == again
    cmp = v.compare(after, again)

    def target_hit(picture, run):
        return picture == ref and run["stop"] == "eos"

    row = dict(
        index=k,
        locale=info["locale"],
        task=info["task"],
        prompt=d.sign(wire),
        earlier=d.sign(before),
        updated=d.sign(after),
        browser=d.sign(again),
        steps_goal=len(ref.events) + 1,
        cap=CAP,
        available=len(ref.events) + 1 <= CAP,
        initial_steps=len(h.events),
        earlier_target=target_hit(f, before),
        updated_target=target_hit(g, after),
        earlier_stop=before["stop"],
        updated_stop=after["stop"],
        match=cmp,
        changed=before != after,
        changed_pixels=f.visual != g.visual,
    )
    private = dict(
        input=t.encode(request),
        reference=t.encode(target.read_bytes()),
        initial=raw_before,
        updated=raw_after,
        browser=result,
    )
    return row, private


def cases(browser, document, new, root, lessons, oldmodel, updated):
    page, errors, network, start = v.fresh(browser, document)
    assert start["sha256"] == new["report"]["packet_sha256"]
    card = page.evaluate("window.EquiSymbolWriter.card")
    assert card == new["report"]["model"]
    assert page.locator("#version").inner_text() == card["display"]
    try:
        rows = []
        raw = []
        for k, info in enumerate(lessons):
            parsed, private = one(page, k, info, root, oldmodel, updated)
            rows.append(parsed)
            raw.append(private)
    finally:
        v.finish_tab(page, errors, network)
    assert len(rows) == len(raw) == 10
    fields = ("changed", "changed_pixels", "available", "earlier_target", "updated_target")
    facts = {k: sum(r[k] for r in rows) for k in fields}
    facts.update(
        n=len(rows), exact=sum(r["match"]["exact"] for r in rows), network=len(network), boot=start
    )
    return rows, raw, facts


def main(install_pin, web_pin, draft_pin):
    clock = perf_counter()
    bounds = d.old.src.bounds(8, False)
    result = HERE / "result.json"
    if not __debug__ or d.sha(HERE / "protocol.md") != PLAN or result.exists():
        raise ValueError("Preserve the original return test")
    release = d.authenticated(d.PUBLIC / "result.json", install_pin)
    base = d.authenticated(v.PUB / "result.json", web_pin)
    draft = d.authenticated(t.PUBLIC / "result.json", draft_pin)
    assert draft["release"] == web_pin and draft["training"] == base["training"]
    for name, stamp in {**release["bindings"], **base["package"]["bindings"]}.items():
        assert d.sha(name) == stamp
    template = base["package"]["html_sha256"]
    assert d.sha(v.ART) == template == draft["html"]
    current = release["checks"]["guided"]
    assert current["fit"] == base["training"]
    original = v.emit.engine.LOCAL / "guided" / "writer.safetensors"
    initial = current["inventory"]["checkpoint"]
    assert d.sha(original) == initial == base["package"]["model"]["sha256"]
    folder = d.LOCAL / "results/guided"
    after = folder / "export" / "writer.safetensors"
    signature = current["raw_files"]["export/writer.safetensors"]
    export = d.authenticated(after.parent / "manifest.json", current["correction"]["export"])
    assert signature == d.sha(after) == export["files"]["writer.safetensors"]
    assert signature != initial and export["updates"] == 2
    with TemporaryDirectory(dir="/tmp") as temp:
        work = Path(temp)
        install(release, work)
        shell, images = revise._read(v.ART, template)
        _, same, a, control = pack(work, "original", template, original, initial)
        assert shell == same and images == a
        assert control["report"]["before"] == control["report"]["after"]
        del a
        file, unchanged, b, corrected = pack(work, "corrected", template, after, signature)
        assert shell == unchanged and images["weights"] != b["weights"]
        assert all(b[k] == val for k, val in images.items() if k != "weights")
        assert (
            corrected["report"]["before"] == control["report"]["before"] != corrected["report"]["after"]
        )
        oldmodel = Model.load(original, initial).writer.writer
        updated = Model.load(after, signature).writer.writer
        start = perf_counter()
        fresh = v.web.payload(updated.camera, updated.model)
        build_seconds = perf_counter() - start
        assert fresh == b
        identical = [k for k in fresh if b[k] == images[k]]
        diff = {"begin": revise.START, "end": revise.END}
        x, y = (z["weights"] for z in (images, b))
        assert x[: revise.START] == y[: revise.START] and x[revise.END :] == y[revise.END :]
        import numpy as np

        diff["changed_words"] = int(np.count_nonzero(np.frombuffer(x, "<u4") != np.frombuffer(y, "<u4")))
        source = d.read(d.replay.PUBLIC / "result.json")
        assert (
            d.sha(d.replay.PUBLIC / "result.json")
            == release["prerequisites"][str(d.replay.PUBLIC / "result.json")]
        )
        plan = d.lesson_images(work, source["before"])
        assert plan == release["lessons"]
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=base["options"])
            try:
                version = browser.version
                rows, raw, facts = cases(browser, file, corrected, work, plan, oldmodel, updated)
            finally:
                browser.close()
        PRIVATE.mkdir(parents=True, exist_ok=True)
        archive = PRIVATE / "comparison.jsonl.gz"
        if not archive.exists():
            pin = v.save_rows(archive, raw)
        else:
            pin = d.sha(archive)
            for existing, current in zip(v.load_rows(archive, pin), raw, strict=True):
                assert existing == current
    cost = d.receipt(bounds, clock)
    assert not cost["swap_bytes"] and cost["seconds"] <= 3600
    passed = bool(base["research_demo"] and draft["transport"] and facts["exact"] == 10)
    d.write(
        result,
        dict(
            protocol=PLAN,
            browser=web_pin,
            drafts=draft_pin,
            install=install_pin,
            bindings={
                str(f): d.sha(f)
                for f in (
                    Path(__file__).relative_to(Path.cwd()),
                    "equisymbol/revise.py",
                    Path(t.__file__).relative_to(Path.cwd()),
                )
            },
            original=control,
            updated=corrected,
            retained=identical,
            change=diff,
            chromium=version,
            build_seconds=build_seconds,
            rows=rows,
            counts=facts,
            raw=pin,
            passed=passed,
            resources=cost,
        ),
    )
    print("terminal", d.sha(result), facts["exact"], passed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
