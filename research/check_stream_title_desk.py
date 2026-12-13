"""Live illustration checks. Read hashes from both sealed rosters, retain user edits separately."""

from __future__ import annotations
from base64 import b64decode
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_subject_desk import checked, VERIFY, OUTCOME
from radial.stream_subject import decode, identified
from radial.stream_exchange import loads, dumps
from radial.stream_visible import Visible
from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import realize
from research import locate_stream_titles as locator
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt

BASE = "http://127.0.0.1:8180"
URL = BASE + "/?mode=reference&writer=subject"
OUT = locator.PUB / "browser.json"
FOLDER = locator.PRIVATE / "browser"
LOCATIONS = "908004b2ae4240c9329ddc84ad82fd8c923b0883800b61a12d7c75448f853a2c"
SAMPLE = "水这个汉字是如何演变的？"
INGRESS = [
    "radial/stream_subject_desk.py",
    "radial/stream_quotation_choice.py",
    "radial/stream_desk.py",
    "radial/desk/desk.js",
    "radial/desk/index.html",
    "radial/desk/desk.css",
    "radial/stream_subject.py",
    "radial/stream_placement_reader.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_visual_answer.py",
    "radial/stream_reference.py",
]


def chosen(joint):
    assert sha(locator.REGISTER) == LOCATIONS
    card = read(locator.REGISTER)
    cases = list(load_rows(locator.ASSETS / "visits.jsonl.gz", card["files"]["visits.jsonl.gz"]))
    result = read(locator.PUB / "result.json")
    ledger = locator.PRIVATE / "score"
    calls = list(load_rows(ledger / "early.jsonl.gz", result["decoded"]["early"]["ledger"]))
    marks = load_rows(ledger / "judgments.jsonl.gz", result["rows"])
    examples = {}
    for r in marks:
        if r["arm"] == "early" and r["cohort"] in ("history", "fresh") and r["selection"] == "consult":
            examples.setdefault((r["cohort"], r["language"], r["grade"]["main"]), r["reply"])
    assert len(cases) == len(calls) == 4608 and len(examples) == 8
    for (cohort, lang, ok), i in sorted(examples.items(), key=lambda kv: kv[1]):
        case = cases[i]
        page = locator.packet(joint, case)
        yield dict(index=i, group=cohort, language=lang, complete=ok), page, case["selection"], calls[i]


def challenge(token):
    # A post-training arbitrary 75 by 79 non-square mark. No character name.
    value = sha256(token.encode()).digest()
    chip = Image.frombytes("1", (16, 16), value)
    picture = chip.resize((75, 79), Image.Resampling.NEAREST).convert("RGBA")
    io = BytesIO()
    picture.save(io, format="PNG")
    return picture, dict(name="untitled.png", mimeType="image/png", buffer=io.getvalue())


def original(joint, packet):
    data = b64decode(packet["eqg"], validate=True)
    out = joint.read(loads(data, joint)).cells
    assert out.fingerprint == packet["fingerprint"] and len(out) == packet["cells"]
    for c, r in zip(out.cells, packet["items"], strict=True):
        assert c.text == r["text"]
        if c.text is None:
            assert c.digest == r["digest"]
            if "src" in r and not r.get("thumbnail"):
                im = Image.open(BytesIO(b64decode(r["src"]))).convert("RGBA")
                assert im.size == (c.width, c.height) and im.tobytes() == c.rgba
    return out, sha256(data).hexdigest()


def draw_check(joint, r):
    written, digest = original(joint, r["output"])
    trace = r["trace"]
    assert trace["call"]["method"] == "interval" and r["author"] == "subject"
    selected = [p["sha"] for p in trace["selections"]]
    # An unseen printed text character may also have no optical reading. Only
    # the gallery image actions denote addresses. Reconstruct the entire stream.
    bank = Folio(())
    if r.get("article"):
        drawings, _ = original(joint, r["article"])
        assert trace["drawing_layer"]["current"] == drawings.fingerprint
        assert [g.digest for g in drawings.cells] == [s["image"] for s in trace["illustrations"]]
        bank = drawings.take([item["references"][0] for item in trace["images"]])
        assert [g.digest for g in bank.cells] == [r["sha"] for r in trace["images"]]
        for item in trace["selections"]:
            assert item["references"]
            assert all(drawings.cells[i].digest == item["sha"] for i in item["references"])
    else:
        assert not selected and not trace["illustrations"]
    recovered = realize(joint, bank, [s["action"] for s in trace["steps"]])
    assert recovered.raw == r["raw"] and recovered.stop == r["status"]
    # The optional font view may substitute typography for physical byte
    # carriers. Bind both surfaces. Only the pre-display packet is compared
    # to the archived training-time engine, and every image must survive.
    if "canonical_output" in r:
        assert recovered.visual.fingerprint == r["canonical_output"]
        ink = Visible.load(joint).eyes.display(joint, recovered.visual)
        assert ink.strip_labels() == written.strip_labels()
        digest = sha256(dumps(joint.encode(recovered.visual))).hexdigest()
    else:
        assert recovered.visual.strip_labels() == written.strip_labels()
    gallery = {g.digest for g in bank.cells}
    assert [g.digest for g in written.cells if g.digest in gallery] == selected
    assert [bank.cells[j].digest for j in recovered.addresses] == selected
    return digest, selected


def invoke(pg, whole, name, button="#submit"):
    start = perf_counter()
    with pg.expect_response(
        lambda r: r.url.endswith("/api/glyph") and r.request.post_data_json["op"] == "generate",
        timeout=90000,
    ) as seen:
        pg.locator(button).click()
    raw = seen.value.body()
    rows = [json.loads(s) for s in raw.splitlines()]
    reply = rows[-1]
    if reply["event"] != "result":
        raise RuntimeError(str(reply)[:240])
    pg.locator("#submit:enabled").wait_for(state="attached")
    pg.locator("#resultNotice").wait_for(state="visible")
    assert pg.locator("#sourceName").text_content().startswith("EquiSymbol")
    whole.append(dict(name=name, reply=reply))
    return reply, dict(
        wall=perf_counter() - start,
        reply=reply["seconds"],
        total=reply["total"],
        archive=sha256(raw).hexdigest(),
        events=len(rows),
    )


def intervention(pg, joint, before, index, records):
    # Replace the first drawing the model actually returned. Preserve the whole entry.
    trace = before["trace"]
    pos = trace["selections"][0]["references"][0]
    pg.locator("#articleEdit").click()
    pg.locator("#editor").wait_for(state="visible")
    if pos:
        pg.locator("#editStrip button").nth(pos).click()
        pg.wait_for_function(
            "i=>document.getElementById('editTitle').textContent.includes(' '+i+' /')", arg=pos + 1
        )
    synthetic, payload = challenge(VERIFY + "/intervention/" + str(index))
    glyph = Glyph.from_image(synthetic)
    pg.locator("#art").set_input_files(payload)
    pg.locator("#askEdited:visible:enabled").wait_for()
    trial, timing = invoke(pg, records, "replacement-" + str(index), "#askEdited")
    digest, selected = draw_check(joint, trial)
    pg.locator("#changedDrawings").wait_for(state="visible")
    updated = trial["trace"]
    layer = updated["drawing_layer"]
    assert updated["call"] == trace["call"] and layer["original"] == before["article"]["fingerprint"]
    assert layer["changed"] == [pos] and updated["edited"]
    for j, (left, right) in enumerate(
        zip(trace["illustrations"], updated["illustrations"], strict=True)
    ):
        if j == pos:
            assert right["source"] == "user" and right["stage"] is None and right["sha"] is None
            assert right["image"] == glyph.digest != left["image"]
        else:
            assert right == left
    if glyph.digest in selected:
        body, _ = original(joint, trial["output"])
        assert any((g.width, g.height, g.rgba) == (75, 79, synthetic.tobytes()) for g in body.cells)
    return dict(
        index=index,
        position=pos,
        original=layer["original"],
        changed=layer["current"],
        image=glyph.digest,
        packet=digest,
        copied=glyph.digest in selected,
        timing=timing,
    )


def browser(pg, joint, private):
    errors = []
    pg.on("pageerror", lambda exc: errors.append(str(exc)[:142]))
    with pg.expect_response("**/api/model") as opening:
        pg.goto(URL)
    stamp = opening.value.json()
    assert stamp["desk"]["extensions"]["locate_subject"] == VERIFY
    pg.wait_for_function("document.getElementById('writer').value==='subject'")
    outputs, examples, edits = [], [], []
    for tag, title, pred, expected in chosen(joint):
        i = tag["index"]
        pg.locator("#question").fill(title.project())
        reply, timing = invoke(pg, outputs, "ask-" + str(i))
        digest, images = draw_check(joint, reply)
        what = reply["trace"]["call"]["selection"]
        key = decode(joint, title, what)
        assert key == decode(joint, title, pred)
        for k in ("left", "right", "projection", "source", "code", "surface", "coordinate"):
            assert what[k] == pred[k]
        checks = dict(
            pixels=reply.get("canonical_output", reply["output"]["fingerprint"]) == expected["pixels"],
            images=images == expected["images"],
            packet=digest == expected["packet"],
            raw=reply["raw"] == expected["raw"],
            stop=reply["status"] == expected["stop"],
        )
        print(i, tag["complete"], checks, round(timing["reply"], 3), flush=True)
        examples.append(
            dict(
                **tag,
                tests=checks,
                key=what["coordinate"],
                pictures=len(images),
                anonymous=len(reply["output"]["objects"]),
                display_alternate="canonical_output" in reply,
                display=reply["output"]["fingerprint"],
                timing=timing,
            )
        )
        if tag["complete"]:
            edits.append(intervention(pg, joint, reply, i, outputs))
    pg.locator("#question").fill(SAMPLE)
    before, t = invoke(pg, outputs, "water")
    packet, returned = draw_check(joint, before)
    name = decode(joint, identified(joint, SAMPLE), before["trace"]["call"]["selection"])
    pg.evaluate("window.scrollTo(0,0)")
    pg.screenshot(path=private / "example.png")
    act = intervention(pg, joint, before, "water", outputs)
    pg.evaluate("window.scrollTo(0,0)")
    pg.screenshot(path=private / "changed.png")
    edits.append(act)
    after, _ = invoke(pg, outputs, "restored")
    assert (
        draw_check(joint, after) == (packet, returned)
        and not pg.locator("#changedDrawings").is_visible()
    )
    assert after["article"]["fingerprint"] == before["article"]["fingerprint"]
    assert not errors
    data = save_rows(private / "actions.jsonl.gz", outputs)
    return dict(
        ledger=data,
        requests=len(outputs),
        port=8180,
        release=stamp["bundle"],
        cases=examples,
        copy_checks=edits,
        all_equal=all(all(v["tests"].values()) for v in examples),
        copies=sum(r["copied"] for r in edits),
        sample=dict(
            key=name.project(),
            question=SAMPLE,
            selection=returned,
            status=before["status"],
            packet=packet,
            timing=t,
            reset=True,
        ),
    )


def main(proof):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or proof != VERIFY or FOLDER.exists() or OUT.exists():
        raise ValueError("Require an unevaluated browser and the signed recount")
    checked(proof)
    files = {name: sha(name) for name in INGRESS + ["research/check_stream_title_desk.py"]}
    joint = locator.docs.language()[1]
    with TemporaryDirectory(dir=locator.PRIVATE) as tmp:
        private = Path(tmp)
        with sync_playwright() as p:
            c = p.chromium.connect_over_cdp("http://127.0.0.1:9478").new_context(
                viewport=dict(width=1340, height=945), accept_downloads=False
            )
            try:
                report = browser(c.new_page(), joint, private)
            finally:
                c.close()
        assert all(sha(k) == v for k, v in files.items())
        report.update(
            implementation=files,
            verified=proof,
            original=OUTCOME,
            workstation="cpu",
            examples={s.name: sha(s) for s in private.glob("*.png")},
            client=receipt(cg, t),
        )
        private.rename(FOLDER)
    write(OUT, report)
    print(sha(OUT), report["all_equal"], report["copies"], report["client"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
