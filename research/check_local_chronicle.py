"""Offline tests for the additional volume. Public reports contain only aggregates."""

from __future__ import annotations
import base64
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

from radial import form_ink as ink
from radial import form_archive as local
from radial.form_material import BASE, DATA, read, sha
from radial.build_chronicle import ADDRESS, DEFAULT, render
from radial.build_local_chronicle import CERT, INDEX
from radial.build_pocket import VOCAB
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio
from radial.stream_ink_sheet import sheet, unpack
from radial.trace_forms import Edition
from research.check_question_type import font
from research.chronicle_sources import save
from research.chronicle_requests import PRIVATE, RESERVE
from research.chronicle_browser_parity import exercise, compare, RESERVATION
from research.check_chronicle_browser import CHINESE, ENGLISH, all_plates

PLATES = local.PUBLIC / "type_plates.json"
PREVIEW = local.LOCAL / "layout.html"
FIXTURE = local.LOCAL / "dummy.html"


def private_fixture():
    # No original labels or predictions. Only a UI fixture for transport checks.
    seed = font(DATA / "reader/fixture.html")
    assert seed["pins"] == {"fixture": "UNTRAINED / DO NOT DISTRIBUTE"}
    data = font(PREVIEW)
    assert data["preview"]
    for key in ("net", "camera", "pins", "criteria", "split"):
        data[key] = seed[key]
    data["preview"] = False
    raw = render(data).replace(
        b"<body>", b"<body><header>PRIVATE UNTRAINED INTERFACE FIXTURE</header>", 1
    )
    FIXTURE.write_bytes(raw)
    return FIXTURE


def ready(p):
    p.locator("body[data-ready=true] #read[aria-busy=false], #status.error").first.wait_for(
        state="attached"
    )
    assert not p.locator("#status.error").count()
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1")


def ui(p, src, volume, trained):
    loc = p.locator
    p.goto(src.resolve().as_uri(), wait_until="domcontentloaded")
    ready(p)
    vm = volume
    counts = Counter()
    cases = []

    def act(key):
        loc(key).click()
        ready(p)

    def file(name, buf, mime="image/png"):
        loc("#imageFile").set_input_files(dict(name=name, buffer=buf, mimeType=mime))
        ready(p)

    def inspect(original, typed=None, kind=None):
        p.evaluate("""()=>{
          window.zipped=new Promise(resolve=>{
             document.addEventListener("equiform-export",async ({detail})=>{
                const u=new Uint8Array(await detail.blob.arrayBuffer()),a=[];
                for(let i=0;i<u.length;i+=8192)
                    a.push(String.fromCharCode(...u.slice(i,i+8192)));
                resolve(btoa(a.join("")));
             },{once:true});
          });
        }""")
        act("#bundle")
        raw = base64.b64decode(p.evaluate("window.zipped"), validate=True)
        with ZipFile(BytesIO(raw)) as z:
            assert z.testzip() is None and len(z.namelist()) == 5
            msg = json.loads(z.read("selection.json"))
            packet = z.read("address.bin")
            fs = unpack(z.read("ask.html"))
            got = unpack(z.read("glyphs.html"))
            assert Folio.read(z.read("glyphs.png")) == got
        assert fs == original and msg["pins"] == vm.pins and msg["edition"] == "private"
        result = vm.deliver(fs, packet=packet, typed=typed)
        assert result.reply == got and not any(result.detail["channel"]["corrected"])
        for k in ("position", "order", "heading", "stop", "page", "channel", "exact_plate"):
            assert result.detail[k] == msg[k], k
        assert [x["source"] for x in msg["fields"]] == [x["source"] for x in result.detail["fields"]]
        code = msg["output"][0]["code"]
        if typed:
            assert vm.codec.decode(code["ids"]) == typed[msg["position"]]
        else:
            assert not code
        if kind:
            assert msg["heading"] is None and msg["exact_plate"]["source"]["collection"] == kind
            assert loc("#provenance").is_visible()
            counts["exact_plates"] += 1
        if trained:
            t = vm.deliver(fs)
            counts["native_comparisons"] += 1
            counts["native_wire_matches"] += int(t.packet == packet)
            counts["native_picture_matches"] += int(t.reply == got)
        counts["bundles"] += 1
        counts["cells"] += len(fs)
        counts["replies"] += len(got)
        cases.append(dict(wire=packet.hex(), question=fs.fingerprint, answer=got.fingerprint))
        return result

    assert loc("#q").input_value() == "馬"
    first = inspect(vm.text("馬"), "馬")
    assert first.detail["heading"] == "馬"
    counts["horse_fields"] = len(first.detail["fields"])
    for q in (CHINESE, ENGLISH, "π" if "π" in vm.prints else "?"):
        act("[data-tab=ask]")
        loc("#q").fill(q)
        act("#read")
        got = inspect(vm.text(q), q)
        if len(q) == 1:
            assert got.detail["heading"] is None
        if q == CHINESE:
            # A fresh producer creates a sheet with no browser metadata or labels.
            file("separate-carrier.html", sheet(vm.text(q)), "text/html")
            other = inspect(vm.text(q))
            assert got.packet == other.packet and got.reply == other.reply
            counts["anonymous_roundtrip"] += 1
    for kind in local.ARCHIVES.values():
        hit = next(r for r in vm.refs if r["collection"] == kind)
        raw = vm.art(hit["png"])
        file("image.png", raw)
        answer = inspect(Folio((ink.addressed_picture(raw),)), kind=kind)
        assert answer.detail["exact_plate"]["source"] == hit
        assert answer.reply == answer.original
    return counts, cases


def lenses(p, volume):
    p.goto(PREVIEW.resolve().as_uri(), wait_until="domcontentloaded")
    ready(p)
    verified, wall = all_plates(p, PREVIEW, 21943)
    assert {k for i, j, k, h in verified} == set(range(21943))
    for i, j, k, h in verified:
        assert volume.rows[i]["fields"][j] == k
        assert volume.board.rows[i][j] == volume.refs[k]["png"] == h
    return dict(
        full=len(verified),
        rejected_mutants=len(verified),
        elapsed_s=wall,
        source_count=dict(Counter(r["collection"] for r in volume.refs)),
        addresses=sha(json.dumps(verified, separators=(",", ":")).encode()),
    )


def main(mode, html=None, public=None, eye=None):
    if mode not in {"plates", "controls", "release"}:
        raise ValueError("Unknown check")
    train = mode == "release"
    archive = local.material(INDEX)
    if train:
        import torch

        torch.set_num_threads(1)
        src = local.FILENAME
        read(src, html)
        a = json.loads(read(local.NOTE, eye))
        read(local.DESCRIPTORS, a["vectors"])
        read(DEFAULT, public)
        pins = json.loads(ADDRESS.read_text())
        srcdata = font(src)
        assert srcdata["pins"] == dict(**pins, public=public, local_camera=eye, local_index=INDEX)
        release = json.loads(read(BASE / "freeze.json", pins["emissions"]))
        assert release["bindings"][str(RESERVE)] == RESERVATION
        trust = json.loads(read(RESERVE, RESERVATION))
        reqs = json.loads(read(PRIVATE, trust["source"]))
        chosen = [r for r in reqs if r["split"] in ("legacy", "direct")]
        assert len(chosen) == 192 and len(reqs) == 7074
        directory = local.LOCAL / "parity"
        directory.mkdir()
        path = directory / "deliveries.jsonl.gz"
        native = DATA / "deliveries/responses.jsonl.gz"
        read(native, release["files"][native.name])
        volume = Edition.load(private=True)
    else:
        src = PREVIEW if mode == "plates" else private_fixture()
        srcdata = font(src)
        volume = Edition(srcdata, StreamCodec.load(VOCAB))
    assert srcdata["book"] == archive["book"] and volume.private
    del srcdata, archive
    requests = []
    errors = []
    stamp = perf_counter()
    out = dict(
        script=sha(Path(__file__).read_bytes()),
        archive=INDEX,
        mode=mode,
        dependencies={
            name: sha(Path(name).read_bytes())
            for name in (
                "radial/trace_forms.py",
                "research/check_chronicle_browser.py",
                "research/chronicle_browser_parity.py",
            )
        },
    )
    with sync_playwright() as t:
        browser = t.chromium.connect_over_cdp("http://127.0.0.1:9478")
        c = browser.new_context(
            offline=True, accept_downloads=False, viewport=dict(width=1360, height=932)
        )
        try:
            p = c.new_page()
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("request", lambda r: requests.append(r.url.partition(":")[0]))
            out.update(offline=True, chromium=browser.version)
            if mode == "plates":
                out.update(lenses(p, volume))
            else:
                control, local_cases = ui(p, src, volume, train)
                out["controls"] = control
                if train:
                    save(directory / "replay.json", local_cases)
                    out["replay"] = sha((directory / "replay.json").read_bytes())
                    out["timing"] = exercise(p, chosen, path, src)
            assert not errors and set(requests) <= {"blob", "file", "data"}, errors[:1]
        finally:
            c.close()
    if train:
        checks = compare(chosen, path, native)
        disagreements = checks.pop("different")
        save(directory / "different.json", disagreements)
        out.update(
            parity=checks,
            reader=html,
            public=public,
            vector_receipt=eye,
            plate_receipt=sha(PLATES.read_bytes()),
            disagreements=len(disagreements),
            exceptions=sha((directory / "different.json").read_bytes()),
            roster=RESERVATION,
            native=release["files"][native.name],
            responses=sha(path.read_bytes()),
        )
        assert sha(src.read_bytes()) == html and sum(v["total"] for v in checks["scope"].values()) == 192
    out["wall"] = perf_counter() - stamp
    if train:
        save(CERT, out)
    elif mode == "plates":
        save(PLATES, out)
    else:
        FIXTURE.unlink()
    print(
        mode,
        out.get("controls", {}),
        out.get("parity", {}).get("counts", {}),
        out.get("full"),
        out["wall"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use a checked interpreter")
    os.umask(0o077)
    main(*sys.argv[1:])
