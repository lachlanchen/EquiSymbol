"""Verify the delivered comparison on all nine books and the normal local client.

The trial of bounded evidence did not qualify for use. Reissue the full
comparison. Each request remains a failure if any of the checks fail.
"""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
import ilm_client as cli
from equisymbol.document_eye import pages
from research.reading_conversation import browser, integration
from research.reading_evidence import votes, study as u
from research.reading_library.write import CORE
from . import order, study as s, write
from .study import c, p


STAGE = "application"
ROWS = "live.gz"
FIELDS = ("query", "ranks", "pixels", "logits", "choice", "answer", "ink", "stop")


def verify(reply, entry):
    q, expected, original, source = entry
    record = reply.record
    ref = record["citation"]
    image = record["evidence"]
    result = record["written"]["wide"]
    rank = ref["rank"]
    order = sorted(rank["results"], key=lambda item: item["first_rank"])
    old = expected["rows"]
    n = expected["choice"]["read"]
    assert rank["method"] == "compare"
    assert len(order) == len(old) == rank["compared"] == 5
    assert all(r["first_rank"] == i for i, r in enumerate(order, 1))
    pixels = all(
        r["comparison"]["page"] == r["rgb"] == b["rgb"]
        for r, b in zip(order, old, strict=True)
    )
    query = q["ink"] == rank["query"] == image["question"]["rgb"] == result[
        "question"
    ] and all(r["comparison"]["question"] == q["ink"] for r in order)
    for name, key in (("question.png", "question"), ("original.png", "source")):
        if name in reply.files:
            with Image.open(BytesIO(reply.files[name])) as actual:
                assert pages.identity(actual.convert("RGB")) == image[key]["rgb"]
    logits = all(
        r["comparison"]["logits"] == b["by"]["normal"]["logits"]
        and r["comparison"]["margin"] == b["by"]["normal"]["margin"]
        for r, b in zip(order, old, strict=True)
    )
    assert ref["pdf"] == source and ref["book"] == p.ALL[q["group"]]
    assert (
        rank["results"][0]["page"] == ref["number"]
        and rank["results"][0]["rgb"] == ref["rgb"]
    )
    assert ref["rgb"] == result["view"] == image["source"]["rgb"]
    assert (
        result["budget"] == original["budget"] == 2560
        and result["writer"] == original["writer"] == "ink"
    )
    assert (
        reply.summary()["page"] == ref["number"]
        and reply.text == result["answer"]["text"]
    )
    assert reply.stop == result["answer"]["stop"]
    checks = dict(
        query=query,
        ranks=[r["page"] for r in order] == q["top"],
        pixels=pixels,
        logits=logits,
        choice=ref["number"] == n and ref["rgb"] == original["view"],
        answer=reply.text == original["answer"]["text"]
        and reply.complete == original["answer"]["valid"],
        ink=all(
            c.digest(reply.files["wide-" + k]) == original["files"][k] for k in CORE
        ),
        stop=reply.stop == original["answer"]["stop"],
    )
    assert set(checks) == set(FIELDS)
    return dict(
        checks=checks,
        elapsed=reply.seconds,
        search=rank["search"],
        comparison=rank["elapsed"] - rank["search"],
        citation=ref,
        output=result,
        hashes=record["sha256"],
    )


def sample(pin):
    proof = s.read("check", pin)
    report = s.read("result", proof["result"])
    assert not report["summary"]["books"]["eligible"]
    release = s.read("seal", report["seal"])
    out = s.read("write", release["write"])
    addresses = s.read("order", out["order"])
    scores = u.read("votes", addresses["old_votes"])
    cases, base, *_ = order.packets(scores)
    result = []
    for i, item in enumerate(s.rows(out, write.LEDGER)[:72]):
        q = cases[i]
        data = votes.pack(scores, cases, i)
        idx = data["choice"]["read"]
        rgb = next(r["rgb"] for r in data["rows"] if r["page"] == idx)
        original = item["rows"][rgb]["data"]["item"]["record"]
        assert original["question"] == q["ink"] and original["view"] == rgb
        result.append((q, data, original, base["volumes"][p.ALL[q["group"]]]["source"]))
    assert len(result) == 72
    return result


def issued(client, entries):
    ledger = []
    for i, entry in enumerate(entries):
        q = entry[0]
        assert q["i"] == i
        t = perf_counter()
        try:
            answer = client.ask(
                q["text"], mode="wide", book=p.ALL[q["group"]], compare_pages=True
            )
            elapsed = perf_counter() - t
            record = verify(answer, entry)
        except (AssertionError, KeyError, ValueError, OSError, cli.ReadingError) as exc:
            elapsed = perf_counter() - t
            record = dict(
                checks=dict.fromkeys(FIELDS, False), failure=type(exc).__name__
            )
            print("failed", i, type(exc).__name__, flush=True)
        ledger.append(dict(i=i, seconds=elapsed, **record))
        if (i + 1) % 8 == 0:
            print(
                "through",
                i + 1,
                sum(all(r["checks"].values()) for r in ledger),
                flush=True,
            )
    return ledger


def device(engine, errors, entry, folder, phone):
    q = entry[0]
    tab = browser.open_tab(engine, errors, mobile=phone)
    try:
        tab.locator("#action").select_option("wide")
        tab.locator("#volume").select_option(label=p.ALL[q["group"]])
        tab.locator("#spread").select_option("compare")
        tab.locator("#words").fill(q["text"])
        raw, _ = browser.click(tab, fresh=True)
        reply = cli._checked(raw)
        facts = verify(reply, entry)
        tag = "phone" if phone else "desktop"
        image = folder / (tag + ".png")
        browser.capture(tab, image)
        alternatives = tab.locator("#ranked button")
        assert alternatives.count() == 4
        assert str(reply.summary()["page"]) in tab.locator("#where").inner_text()
        alt = reply.record["citation"]["rank"]["results"][1]["page"]
        alternatives.first.click()
        assert tab.locator("#number").input_value() == str(alt)
        assert tab.locator("#spread").input_value() == "single"
        tab.locator("#words").fill(q["text"])
        chosen, _ = browser.click(tab, fresh=True)
        cited = cli._checked(chosen).record["citation"]
        assert cited["number"] == alt and not cited.get("rank")
        assert cited["rgb"] == next(
            x["rgb"] for x in entry[1]["rows"] if x["page"] == alt
        )
        return dict(
            view=tag, image=c.sha(image), checks=facts["checks"], alternative=True
        )
    finally:
        tab.close()


def executable(folder, entry):
    q = entry[0]
    cmd = [
        str(integration.EXECUTABLE),
        q["text"],
        "--mode",
        "wide",
        "--book",
        p.ALL[q["group"]],
        "--compare-pages",
        "--out",
        "retained",
    ]
    lines = subprocess.run(cmd, capture_output=True, cwd=folder, timeout=290, text=True)
    assert lines.returncode in (0, 3), lines.stderr[:165]
    reply = integration.saved(folder / "retained")
    assert json.loads(lines.stdout)["page"] == reply.summary()["page"]
    return verify(reply, entry)["checks"]


def main(pin):
    t, link = s.begin(
        STAGE,
        *write.FILES,
        s.path("check"),
        s.path("seal"),
        s.path("write"),
        s.path("result"),
        s.R / "browse.py",
        "tools/ilm",
        "tools/ilm-read",
        "ilm_client.py",
        "research/reading_conversation/browser.py",
        "research/reading_conversation/integration.py",
        "research/reading_conversation/layout.py",
        *(
            s.S / k
            for k in (
                "candidate_pages.py",
                "books.py",
                "session.py",
                "room.py",
                "room.js",
                "room.html",
                "room.css",
            )
        ),
    )
    client = cli.Reader()
    assert client.capabilities()["compare_pages"]
    records = sample(pin)
    issues = []
    # Screen and executable probes are outside the 72-call clock.
    with TemporaryDirectory(dir=s.W) as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        engine = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tabs = [
                device(engine, issues, records[i], folder, j)
                for j, i in ((False, 0), (True, 40))
            ]
        finally:
            engine.close()
        line = executable(folder, records[40])
        assert not issues, issues[:2]
    calls = issued(client, records)
    counts = {k: sum(v["checks"][k] for v in calls) for k in FIELDS}
    failures = sum("failure" in r for r in calls)
    hits = sum(all(v["checks"].values()) for v in calls)
    s.publish(
        STAGE,
        t,
        link,
        verification=pin,
        files={ROWS: c.rows(s.W / ROWS, calls)},
        tabs=tabs,
        executable=line,
        failures=failures,
        counts=counts,
        exact=hits,
        parity=hits == 72
        and all(line.values())
        and all(all(x["checks"].values()) for x in tabs),
        timing={
            k: votes.timing([r[k] for r in calls if k in r])
            for k in ("seconds", "elapsed", "comparison", "search")
            if any(k in r for r in calls)
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
