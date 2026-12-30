"""Check what arrives at a real client, including the two physical inputs.

Run in a separate one-CPU client with a clean working directory for the
private ledger. The server reads each request independently. It has no
access to the comparison through this interface.
"""

from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import ilm_client as client
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from research.reading_conversation import browser, integration
from research.screen_energy import emit, study as s
from research.visual_dialogue import common as c


A = Path("evidence/stream-v1/passage-application")
W = Path(".local/stream-v1/passage-application")
R = Path("research/passage_application")
PLAN = "0e0641e0c4f39153a531055eafa56e2d4671a13043e0bd3ee3e5becb3c8dc319"
RELEASE = "fb7f66775f0423197ae00b2eba62ae07ddbed83cc396342e279753cd76bcd359"
CHECK = "73e6a258eac5789f38d7cddd09841c3c800aab3b02f143ee2e1fc96ae94988d3"
RAW = "live.jsonl.gz"


def process(pid):
    assert str(int(pid)) == pid and int(pid) > 1
    proc = Path("/proc") / pid
    assert (proc / "cwd").resolve() == Path.cwd().resolve()
    cmd = (proc / "cmdline").read_bytes().split(b"\0")
    assert b"equisymbol.document_eye.room" in cmd and b"--study-only" in cmd
    assert b"--cpu" not in cmd and len(os.sched_getaffinity(int(pid))) == 1
    assert any(
        os.readlink(fd).startswith("/dev/nvidia")
        for fd in (proc / "fd").iterdir()
        if fd.is_symlink()
    )
    group = Path("/sys/fs/cgroup") / (proc / "cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    limits = {
        k: int((group / k).read_text())
        for k in ("memory.max", "memory.swap.max", "memory.peak", "memory.swap.peak")
    }
    assert (
        limits["memory.max"] <= 20 << 30
        and limits["memory.swap.max"] == limits["memory.swap.peak"] == 0
    )
    limits["peak_rss_kib"] = int(
        (proc / "status").read_text().split("VmHWM:")[1].split()[0]
    )
    return limits


def streams(pin):
    assert pin == CHECK
    checked = s.read("check", pin)
    report = s.read("result", checked["result"])
    closed = s.read("closure", report["closure"])
    assert (
        checked["verified"]
        and closed["verified"]
        and closed["emissions"]["lines"] == RELEASE
    )
    receipt = s.read("lines", RELEASE)
    info, images = emit.queries(closed["render"])
    records = list(s.rows(receipt, "lines.jsonl.gz"))
    expected = [(k, v) for k in ("warm", "intact", "other") for v in info[k]]
    assert len(records) == 964 and expected == [(e["part"], e["ref"]) for e in records]
    return records, images, report["closure"]


def digest_boxes(boxes):
    return c.digest(np.asarray(boxes, dtype="<i4").tobytes())


def identify(data, look, payload):
    # Re-crop the uploaded raster using only the delivered rectangles. Recreate
    # the lossless packet independently of the proposed symbols and the GUI.
    with Image.open(BytesIO(data)) as im:
        picture = im.convert("RGB")
        assert all(
            0 <= x < u <= picture.width and 0 <= y < v <= picture.height
            for x, y, u, v in look["boxes"]
        )
        raw = Folio(
            tuple(Glyph.from_image(picture.crop(tuple(box))) for box in look["boxes"])
        )
    comparison = Carrier.make(lexicon(), raw)
    return (
        comparison.payload == payload
        and c.digest(payload) == look["packet"]
        and not comparison.corrections
    )


def condensed(reply, source, query):
    rec = reply.record
    item = rec["reading"]
    assert (
        rec["mode"],
        rec["number"],
        rec["follow"],
        item["reader"],
        item["network"],
    ) == ("study", 1, False, RELEASE, "printed")
    assert (
        item["turn"] == 1
        and not item["previous"]
        and item["question_format"] == "image"
    )
    page = rec["page"]
    capture = item["capture"]
    files = reply.files
    view = item["view"] or page
    assert (
        item["page"] == page["packet"]
        and item["page_marks"] == view["marks"] == page["marks"]
    )
    assert item["answer"]["packet"] == c.digest(files["answer.eqg"])
    assert item["source"]["packet"] == c.digest(files["source.eqg"])
    assert item["question"]["packet"] == c.digest(files["question.eqg"])
    assert view["packet"] == c.digest(
        files["view.eqg"] if item["view"] else files["page.eqg"]
    )
    assert item["answer"]["png"] == c.digest(files["answer.png"])
    loc = item["evidence"]
    assert not loc or loc["boxes"] == page["boxes"][loc["start"] : loc["stop"]]
    return dict(
        stop="complete" if rec["complete"] else "declined",
        text=item["answer"]["text"],
        raw=item["source"]["packet"],
        reading=item["answer"]["packet"],
        picture=item["answer"]["png"],
        query=item["question"]["packet"],
        page=view["packet"],
        question_ink=capture["packet"],
        page_ink=page["packet"],
        upload=identify(source, page, files["page.eqg"]),
        ask=identify(query, capture, files["query-capture.eqg"]),
        cuts=digest_boxes(page["boxes"]),
        query_cuts=digest_boxes(capture["boxes"]),
        start=None if loc is None else loc["start"],
        end=None if loc is None else loc["stop"],
        boxes=None if loc is None else loc["boxes"],
        turn=item["turn"],
        probability=item["probability"],
        previous=item["previous"],
        files=rec["sha256"],
        role=item["action"],
    )


def differences(event, got):
    if event["trace"] is None:
        assert event["reply"]["stop"] == "unavailable"
        return [] if got.get("error") == "Local reader: input" else ["refusal"]
    if "error" in got:
        return ["unexpected refusal"]
    trace = event["trace"]
    expected = dict(
        **event["reply"],
        picture=trace["answer"]["image"],
        query=trace["question"]["sha"],
        page=trace["page"]["sha"],
        upload=True,
        ask=True,
        role="learned" if trace["word"] is not None else "quote",
        **{
            k: trace[k]
            for k in ("turn", "previous", "cuts", "query_cuts", "start", "end", "boxes")
        },
    )
    return [k for k, v in expected.items() if k not in got or got[k] != v]


def evaluate(api, rows, images):
    for i, e in enumerate(rows):
        ref = e["ref"]
        source = images[ref["page"]]
        query = images[ref["question"]]
        if source is None or query is None:
            # Never route this as an ordinary text-only request.
            raise ValueError("A stipulated page or question is missing")
        start = perf_counter_ns()
        try:
            reply = api.ask(query, source, mode="study")
        except client.ReadingError as err:
            ns = perf_counter_ns() - start
            got = dict(error=str(err))
        else:
            ns = perf_counter_ns() - start
            try:
                got = condensed(reply, source, query)
            except (ValueError, AssertionError, KeyError, TypeError, IndexError) as err:
                got = dict(error=type(err).__name__, record=reply.record)
        diff = differences(e, got)
        if diff or i % 64 == 0:
            print(i, e["part"], ns // 1000000, diff, flush=True)
        yield dict(index=i, part=e["part"], ref=ref, ns=ns, observed=got, diff=diff)


def recount(rows, actual):
    groups = {}
    for i, (event, record) in enumerate(zip(rows, actual, strict=True)):
        assert (
            record["index"] == i
            and record["part"] == event["part"]
            and record["ref"] == event["ref"]
        )
        assert record["ns"] > 0 and record["diff"] == differences(
            event, record["observed"]
        )
        groups.setdefault(event["part"], []).append(record)
    assert {k: len(v) for k, v in groups.items()} == dict(warm=4, intact=768, other=192)
    for k, entries in groups.items():
        values = np.array([row["ns"] for row in entries], dtype=np.int64)
        p = np.percentile(values, [50, 95], method="linear")
        errors = {str(row["index"]): row["diff"] for row in entries if row["diff"]}
        score = [
            abs(
                rows[row["index"]]["trace"]["probability"]
                - row["observed"]["probability"]
            )
            for row in entries
            if not row["diff"] and "probability" in row["observed"]
        ]
        groups[k] = dict(
            requests=len(entries),
            seconds=float(values.sum()) * 1e-9,
            p50_ms=float(p[0]) * 1e-6,
            p95_ms=float(p[1]) * 1e-6,
            failures=errors,
            max_probability_difference=max(score, default=None),
            outcomes=dict(
                Counter(row["observed"].get("role", "refusal") for row in entries)
            ),
        )
    return groups


def paired(rows):
    buckets = {}
    for i, e in enumerate(rows):
        if e["part"] != "intact":
            continue
        ref = e["ref"]
        slots = buckets.setdefault(
            (ref["corpus"], ref["view"], ref["position"]), [None, None]
        )
        assert slots[ref["slot"]] is None
        slots[ref["slot"]] = i
    out = {}
    for (collection, layout, _), (a, b) in buckets.items():
        assert rows[a]["ref"]["page"] == rows[b]["ref"]["page"]
        if rows[a]["trace"] is not None and rows[b]["trace"] is not None:
            out.setdefault((collection, layout), (a, b))
    assert len(buckets) == 384 and len(out) == 4
    return out


def interface(tab, rows, images, indices, root):
    loc = tab.locator
    assert tab.goto(browser.ROOT).ok
    loc("#send:enabled").wait_for()
    assert (
        loc("#action").input_value() == "study" and loc("#action option").count() == 1
    )
    assert "GPU" in loc("#state").text_content()
    page = images[rows[indices[0]]["ref"]["page"]]
    loc("#page").set_input_files(
        dict(name="original.png", mimeType="image/png", buffer=page)
    )
    trials = []
    for i, j in enumerate(indices):
        query = images[rows[j]["ref"]["question"]]
        loc("#qfile").set_input_files(
            dict(name="question.png", mimeType="image/png", buffer=query)
        )
        raw, _ = browser.click(tab, fresh=i == 0)
        reply = client._checked(raw)
        r = reply.record["reading"]
        assert (
            r["network"] == "printed"
            and r["reader"] == RELEASE
            and r["number"] == i + 1
        )
        assert r["capture"] and r["changed"] and r["view"]["packet"] != r["page"]
        assert reply.record["follow"] == bool(i)
        if not i:
            assert not differences(rows[j], condensed(reply, page, query))
        else:
            assert r["page"] == trials[0]["page"]
        trials.append(
            dict(
                index=j,
                turn=r["turn"],
                previous=r["previous"],
                page=r["page"],
                input=r["capture"]["packet"],
                answer=r["answer"]["packet"],
                location=r["evidence"] is not None,
            )
        )
    assert tab.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    tab.screenshot(path=str(root / "reading.png"))
    detail = loc("#thread article").nth(1).locator("details").last
    if not detail.evaluate("n=>n.open"):
        detail.locator("summary").click()
    # Reuse each stream after the second question, including the unchanged
    # photograph-derived marks. Do not assume their answers will be alike.
    feed = {}
    for key in ("page", "view"):
        detail.locator("button[data-register=" + key + "]").click()
        loc("#words").fill("Who is mentioned?")
        raw, files = browser.click(tab, fresh=True)
        turned = client._checked(raw)
        v = turned.record["reading"]
        assert (
            v["number"] == 1 and v["input"] == "glyphs" and not turned.record["follow"]
        )
        assert files["page.eqg"] == reply.files[key + ".eqg"]
        feed[key] = dict(page=v["page"], answer=v["answer"]["packet"])
    assert feed["page"]["page"] != feed["view"]["page"]
    loc("#reset").click()
    loc("#paste").click()
    loc("#passage").fill("My train leaves Edinburgh at 9. The next stop is Darlington.")
    loc("#applyPassage").click()
    loc("#words").fill("Where does the train leave from?")
    typed, _ = browser.click(tab, fresh=True)
    r = client._checked(typed).record["reading"]
    assert (
        r["number"] == 1
        and r["input"] == r["question_format"] == "text"
        and not r["capture"]
    )
    assert tab.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    tab.screenshot(path=str(root / "typed.png"))
    return dict(
        questions=trials,
        feedback=feed,
        typed=r["answer"]["packet"],
        screenshots={f.name: c.sha(f) for f in root.glob("*.png")},
    )


def check_ui(rows, images):
    out = []
    issues = []
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for (collection, layout), indices in paired(rows).items():
                mobile = layout == "phone"
                folder = W / (collection + "-" + layout)
                folder.mkdir()
                tab = app.new_page(
                    viewport=dict(width=390, height=844)
                    if mobile
                    else dict(width=1360, height=890),
                    locale="zh-CN" if mobile else "en-US",
                )
                tab.on("pageerror", lambda e: issues.append(type(e).__name__))
                tab.on(
                    "request",
                    lambda r: None
                    if r.url.startswith((browser.ROOT, "blob:", "data:"))
                    else issues.append("external request"),
                )
                result = interface(tab, rows, images, indices, folder)
                out.append(
                    dict(collection=collection, view=layout, mobile=mobile, **result)
                )
                print("browser", collection, layout, indices, flush=True)
                tab.close()
        finally:
            app.close()
    assert len(out) == 4 and not issues, issues
    return out


def check_cli(api, event, images):
    ref = event["ref"]
    source = images[ref["page"]]
    q = images[ref["question"]]
    call = api.ask(q, source, mode="study")
    assert not differences(event, condensed(call, source, q))
    with TemporaryDirectory(dir=W) as location:
        root = Path(location).resolve()
        (root / "q.png").write_bytes(q)
        (root / "p.png").write_bytes(source)
        cmd = str(Path("tools/ilm-read").resolve())
        p = run(
            [
                cmd,
                "--mode",
                "study",
                "--ask-file",
                "q.png",
                "--document",
                "p.png",
                "--out",
                "cli",
            ],
            cwd=root,
            timeout=120,
            capture_output=True,
        )
        assert p.returncode == 0, p.stderr[-320:]
        saved = integration.saved(root / "cli")
        assert saved.files == call.files
        assert not differences(event, condensed(saved, source, q))
        call.save(root / "python")
        assert integration.saved(root / "python").files == saved.files
    return dict(
        answer=call.record["reading"]["answer"]["packet"], assets=call.record["sha256"]
    )


def main(pid, pin):
    from research.turn_memory import desk

    t = c.timeline()
    assert len(os.sched_getaffinity(0)) == 1
    b = c.pins(
        [
            R / "__init__.py",
            R / "live.py",
            c.check(A / "protocol.md", PLAN),
            *desk.FILES,
            "research/screen_energy/emit.py",
            "research/screen_energy/study.py",
            "research/visual_dialogue/common.py",
            "equisymbol/document_eye/standalone.py",
            "equisymbol/desktop_capture.py",
            "equisymbol/stream_camera.py",
            "equisymbol/line_capture.py",
            c.check(s.path("check"), pin),
            c.check(s.path("lines"), RELEASE),
        ]
    )
    api = client.Reader()
    about = api.capabilities()["about"]
    assert (
        about["release"] == RELEASE and about["only"] == "study" and not about["writer"]
    )
    assert about["device"] == "cuda:0" and about["restore_peak_allocated"] > 0
    before = process(pid)
    rows, images, closure = streams(pin)
    assert {r["ref"]["page"] is None or r["ref"]["question"] is None for r in rows} == {
        False
    }
    W.mkdir(parents=True)
    b.update(c.pins([c.check(s.path("closure"), closure)]))
    ledger = c.rows(W / RAW, evaluate(api, rows, images))
    summary = recount(rows, c.consume(W / RAW, ledger))
    result = dict(ledger=ledger, service=about, initial=before, groups=summary)
    exact = not any(v["failures"] for v in summary.values())
    print("client", exact, json.dumps(summary, sort_keys=True)[:720], flush=True)
    if exact:
        result.update(
            cli=check_cli(api, rows[0], images), sessions=check_ui(rows, images)
        )
    result["terminal"] = process(pid)
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 7200
    assert sum(f.stat().st_size for f in W.rglob("*") if f.is_file()) <= 4 << 30
    pin = c.save(
        A / "check.json", dict(**result, cost=cost, bindings=b, verified=exact)
    )
    assert c.read(A / "check.json", pin)["ledger"] == ledger
    print("native", pin, flush=True)
    assert exact


if __name__ == "__main__":
    main(*sys.argv[1:])
