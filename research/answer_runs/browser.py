"""Check camera, writer, original citation and reuse in the actual application."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
import json
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright
import torch

from equisymbol.answer_runs import desk, server, release
from equisymbol.phrase_ink import desk as base, runtime
from equisymbol.coherent_reading import installation
from equisymbol.paired_stream import PairedStrip
from research.phrase_ink import browser as previous, learn
from research.following_ink import browser as prior
from research.ink_translation import browser as old
from research.open_reading import site
from . import camera, emit, study as s
from .study import c

PLAN = "e052a73548f8b64355195500beaca5cc1c56cfebdb6973fabfd606baf513fdd3"
SUMMARY = "application-reading.jsonl.gz"
PER = 4
NOTICE = [
    (
        "The riverside pool opens on 18 June. The indoor pool will reopen on 30 July.",
        "When will the indoor pool reopen?",
    ),
    (
        "南站的接驳车每天上午七点出发。北站的接驳车每天上午八点出发。",
        "北站的接驳车几点出发？",
    ),
    (
        "On Monday, return books to the front desk. On Friday, tickets are also available at the front desk.",
        "Where do I return books?",
    ),
]
MISSING = "What is the price of admission?"
BODY = (
    "desk.py",
    "server.py",
    "cli.py",
    "release.py",
    "decoder.py",
    "tape.py",
    "law.py",
    "evidence.js",
    "evidence.css",
)


@contextmanager
def local(instance):
    with server.foreground(instance) as app:

        class Capture(app.RequestHandlerClass):
            def do_POST(self):
                old._wire.clear()
                return super().do_POST()

            def push(self, **data):
                if data["event"] == "result":
                    data["citation"] = server.REQUEST.get()["citation"]
                old._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Capture
        yield app.url + "/"


def opened(x):
    blob = b64decode(x["packet"], validate=True)
    assert c.digest(blob) == x["sha"]
    return PairedStrip.loads(blob)


def answer(pg, *, files=False, allow_error=False):
    tick = perf_counter()
    with pg.expect_response(lambda x: x.url.endswith("/read")) as request:
        pg.locator("#submit").click()
    pg.wait_for_function("()=>!document.querySelector('#submit').disabled")
    assert request.value.ok and len(old._wire) == 1
    result = json.loads(old._wire[-1])
    if allow_error and result["event"] == "error":
        assert (
            pg.locator("#error").is_visible() and not pg.locator("#ready").is_visible()
        )
        return None
    assert result["event"] == "result" and not pg.locator("#error").is_visible()
    t = result["trace"]
    w = t["writing"]
    assert t["operation"] == "answer" and t["method"] == "page"
    assert t["parameters"] == release.READING
    src = result["source"]
    pair = opened(src)
    q = opened(result["question"])
    assert (
        t["input_sha256"] == src["sha"]
        and t["question_sha256"] == result["question"]["sha"]
    )
    assert len(pair) == t["page_cells"] and len(q) == t["question_cells"]
    assert len(w["steps"]) == pg.locator("#decisions tbody tr").count()
    assert (w["steps"][-1]["action"] == 0) == (w["stop"] == "eos")
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    ans = result["answer"]
    cut = result["citation"]
    if ans is None:
        assert not cut and t["status"] == "declined" and t["bounds"] is None
        assert len(w["steps"]) == 1 and not pg.locator("#save").is_visible()
    else:
        raw = opened(ans)
        citation = opened(cut)
        assert raw.original == raw.reading == citation.reading
        assert pair.select(*t["bounds"]) == citation
        assert t["reply_sha256"] == ans["sha"] and t["citation_sha256"] == cut["sha"]
        assert len(w["intervals"]) == w["matches"] and t["bounds"] == w["intervals"][0]
        n = len(raw)
        assert w["intervals"] == [
            [i, i + n]
            for i in range(len(pair) - n + 1)
            if pair.reading.cells[i : i + n] == raw.reading.cells
        ]
        assert ans["text"] == cut["text"] == "".join(v["written"] for v in w["steps"])
        assert pg.locator("#outputText").text_content() == ans["text"]
        if len(src["text"]) == len(pair):
            assert pg.locator("#window mark").text_content() == ans["text"]
        if files:
            assert old.pull(pg, "save") == b64decode(ans["packet"])
            with pg.expect_download() as item:
                pg.locator(".citation-actions button").nth(1).click()
            assert item.value.path().read_bytes() == b64decode(cut["packet"])
            if w["matches"] > 1:
                first = pg.locator(".match-bar span").text_content()
                pg.locator(".match-bar button").nth(1).click()
                assert first != pg.locator(".match-bar span").text_content()
    if files:
        assert json.loads(old.pull(pg, "log")) == t
    return result, perf_counter() - tick


def examples(pg, kind, assets):
    observations = {}

    def record(tag, snap=False):
        x, time = answer(pg, files=True)
        r, a, b = x["trace"], x["answer"], x["citation"]
        row = old.describe((r, a), time)
        row.update(
            stop=r["writing"]["stop"],
            decision=r["status"],
            locations=r["writing"]["matches"],
            question=x["question"]["text"],
            barriers=r["barriers"],
            cut=b["sha"] if b else None,
        )
        observations[tag] = row
        if snap:
            name = kind + "-" + tag
            for label in ("source", "question", "answer", "citation"):
                obj = x[label]
                if obj:
                    assets[name + "-" + label + ".eqr"] = b64decode(obj["packet"])
                    if obj["original"]:
                        assets[name + "-" + label + ".png"] = b64decode(obj["original"])
            assets[name + ".png"] = pg.screenshot(full_page=True)
            assets[name + ".json"] = (
                json.dumps(r, indent=2, ensure_ascii=False).encode() + b"\n"
            )
        return x

    def begin():
        old.clear(pg, "answer")
        pg.locator("#reader").select_option("page")

    assert pg.locator("#reader").input_value() == "page"
    begin()
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    en = record("picture", True)
    a = en["answer"]
    rep = en["source"]
    if a:
        pg.locator(".citation-actions button").first.click()
        pg.locator('input[value="read"]').check()
        _, r, _, tm = old.run(pg, "read")
        assert r["packet"] == en["citation"]["packet"]
        observations["source_reuse"] = dict(sha=r["sha"], browser_s=tm)
        begin()
        old.attach(pg, b64decode(a["packet"]), "written.eqr")
        pg.locator('input[value="read"]').check()
        _, r, _, tm = old.run(pg, "read")
        assert r["packet"] == a["packet"]
        observations["answer_reuse"] = dict(sha=r["sha"], browser_s=tm)
    for mode in ("eqr", "eqg", "ids", "text"):
        begin()
        if mode == "text":
            pg.locator("#p").fill(site.PRINTS["en"][0])
        elif mode == "ids":
            assert rep["ids"] is not None
            pg.locator("#pType").select_option("tokens")
            pg.locator("#p").fill(json.dumps(rep["ids"]))
        else:
            raw = rep["packet" if mode == "eqr" else "mark_stream"]
            old.attach(pg, b64decode(raw), "passage." + mode)
        pg.locator("#q").fill(site.PRINTS["en"][1])
        item = record("entry_" + mode)
        if mode != "text":
            assert opened(item["source"]).reading == opened(rep).reading
            assert item["answer"] == en["answer"]
    for name, key, lang in [("english", "group", "en"), ("chinese", "visit", "zh")]:
        begin()
        pg.locator("#" + key).click()
        pg.locator("#pRemove").wait_for()
        u = record(name, lang == "zh")
        pg.locator("#another").click()
        old.attach(
            pg, site.r.print_page(old.reader.OTHER[lang], lang), "question.png", "q"
        )
        other = record(name + "_again")
        assert u["source"]["packet"] == other["source"]["packet"]
    for i, (source, question) in enumerate(NOTICE):
        begin()
        pg.locator("#p").fill(source)
        pg.locator("#q").fill(question)
        record("notice" + str(i), True)
    for tag, source, question in [
        ("cross", site.PRINTS["en"][0], prior.Q1),
        ("changed", prior.CHANGE, site.PRINTS["en"][1]),
        ("missing", site.PRINTS["en"][0], MISSING),
    ]:
        begin()
        old.attach(pg, site.r.print_page(source, "en"), "changed.png")
        pg.locator("#q").fill(question)
        record(tag, True)
    begin()
    pg.locator("#reader").select_option("small")
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    tr, resp, _, tm = old.run(pg, "answer")
    assert tr["method"] == "small"
    observations["compact"] = old.describe((tr, resp), tm)
    begin()
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    pg.locator('input[value="translate"]').check()
    tr, t, sr, tm = old.run(pg, "translate")
    previous.validate(pg, sr, tr)
    assert tr["parameters"] == runtime.DELTA
    observations["translation"] = old.describe((tr, t), tm)
    pg.locator("#reuse").click()
    pg.locator("#q").fill(prior.Q1)
    again = record("translated", True)
    assert again["source"]["packet"] == t["packet"]
    old.clear(pg, "translate")
    old.attach(pg, b64decode(sr["packet"]), "reopened.eqr")
    b, back, _, tm = old.run(pg, "translate")
    assert back == t
    observations["restored"] = old.describe((b, back), tm)
    begin()
    old.attach(pg, b64decode(rep["packet"]), "group.eqr")
    pg.locator("#q").fill(site.PRINTS["en"][1])
    assert record("returned")["answer"] == a
    raw = b64decode(rep["packet"])
    begin()
    old.attach(pg, raw[:-1] + bytes([raw[-1] ^ 1]), "damaged.eqr")
    pg.locator("#q").fill("Where?")
    assert answer(pg, allow_error=True) is None
    observations["damaged"] = dict(rejected=True)
    old.clear(pg, "read")
    ink = old.reader.custom()
    old.attach(pg, ink.eqr, "private.eqr")
    tr, u, _, tm = old.run(pg, "read")
    assert opened(u) == ink
    observations["unknown"] = old.describe((tr, u), tm)
    old.clear(pg, "answer")
    return observations


def stratum(key):
    return "-".join(
        [str(key[k]) for k in ("part", "lang", "source", "donor") if k in key]
    )


def observe(pg, doc):
    counts = Counter()
    all_inputs = zip(camera.cases(), s.rows(doc, emit.BOOK), strict=True)
    for i, ((key, p, q), case) in enumerate(all_inputs):
        assert key == case["case"] and i == case["index"]
        tag = stratum(key)
        if counts[tag] >= PER:
            continue
        counts[tag] += 1
        old.clear(pg, "answer")
        pg.locator("#reader").select_option("page")
        old.attach(pg, p, "test.png")
        if isinstance(q, str):
            pg.locator("#q").fill(q)
        else:
            old.attach(pg, q, "question.png", "q")
        replay = answer(pg, allow_error=True)
        result = dict(
            stratum=tag,
            index=i,
            source=key["p"],
            question=key["q"],
            batch=not case["missing"],
            single=replay is not None,
        )
        if replay:
            current, secs = replay
            t = current["trace"]
            written = t["writing"]
            result.update(
                source_ink=t["input_sha256"],
                question_ink=t["question_sha256"],
                answer_ink=t["reply_sha256"],
                citation=t["citation_sha256"],
                stop=written["stop"],
                status=t["status"],
                elapsed=secs,
                input_match=(case["page"], case["question"])
                == (t["input_sha256"], t["question_sha256"]),
            )
            if not case["missing"]:
                ref = case["arms"]["trained_page"]
                seq = [v["action"] for v in ref["decisions"]]
                same = (
                    written["generated_sha256"] == ref["packet"]
                    and written["stop"] == ref["stop"]
                    and ref["status"] == t["status"]
                )
                cut = (
                    t["bounds"] == ref["interval"]
                    and written["source_cut_sha256"] == ref["quote"]
                    and written["matches"] == ref["matches"]
                )
                same_actions = seq == [v["action"] for v in written["steps"]]
                result.update(
                    answer_match=same,
                    location_match=cut,
                    actions_match=same_actions,
                    identical=same and cut and same_actions and result["input_match"],
                )
        yield result
    assert counts and len(counts) == 15 and set(counts.values()) == {PER}


def main(digest, app):
    t, b = s.begin(
        "browser",
        c.check(s.path("audit"), digest),
        c.check(s.A / "application.md", PLAN),
        *prior.bindings(app),
        *previous.emit.BINDINGS,
        *emit.CODE,
        s.ph.R / "browser.py",
        s.R / "browser.py",
        "tools/ilm-draft",
        "tools/ilm-read-write",
        *(
            s.ph.E / k
            for k in ("desk.py", "runtime.py", "cli.py", "runs.js", "runs.css")
        ),
        *(s.E / k for k in BODY),
        gpu=True,
    )
    audit = s.read("audit", digest)
    out = s.read("outputs", audit["outputs"])
    fit = s.read("fit", out["fit"])
    raw = s.read("camera", out["camera"])
    assert (
        app == installation.BROWSER == raw["reader"]
        and fit["files"][learn.WEIGHTS] == release.READING
    )
    assert out["weights"] == fit["terminal"]
    meter = s.earlier.energy.energy()
    tick = perf_counter()
    assets = {}
    obs = {}
    with base.session() as draft:
        instance = desk.Desk(draft)
        assert instance.reader.patch == raw["patch"]
        assert learn.signature(draft.writer.net) != fit["terminal"]
        instance.tasks.select("reader")
        assert learn.signature(instance.pen.net) == fit["terminal"]
        assert instance.writer.net is instance.pen.net
        torch.cuda.synchronize()
        restore = perf_counter() - tick
        print("start", round(restore, 3), flush=True)
        with local(instance) as url, sync_playwright() as player:
            browser = player.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = browser.version
                for k in ("desktop", "phone"):
                    phone = k == "phone"
                    ctx = browser.new_context(
                        viewport=dict(
                            width=390 if phone else 1430, height=844 if phone else 1000
                        ),
                        locale="zh-CN" if phone else "en-US",
                        has_touch=phone,
                        is_mobile=phone,
                        accept_downloads=True,
                    )
                    pg = ctx.new_page()
                    pg.set_default_timeout(70000)
                    errors = []
                    requests = []
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    pg.on("request", lambda r: requests.append(r.url))
                    pg.goto(url)
                    obs[k] = examples(pg, k, assets)
                    if not phone:
                        held = list(observe(pg, out))
                    assert not errors and all(u.startswith(url) for u in requests)
                    print(k, len(obs[k]), flush=True)
                    ctx.close()
            finally:
                browser.close()

        assert learn.signature(instance.pen.net) == fit["terminal"]
    assert obs["desktop"].keys() == obs["phone"].keys()
    for k, row in obs["desktop"].items():
        assert all(
            row.get(col) == obs["phone"][k].get(col)
            for col in (
                "sha",
                "stop",
                "decision",
                "locations",
                "barriers",
                "cut",
                "original",
                "rejected",
            )
        )
    assert len(held) == 60
    files = {SUMMARY: c.rows(s.W / SUMMARY, held)}
    examples_hash = {}
    for name, data in assets.items():
        path = s.A / "examples" / name
        if not path.exists():
            c.install(path, lambda stream: stream.write(data))
        assert path.read_bytes() == data
        examples_hash[name] = c.digest(data)
    columns = (
        "single",
        "batch",
        "input_match",
        "answer_match",
        "actions_match",
        "location_match",
        "identical",
    )

    def summary(rows):
        return dict(
            total=len(rows), **{k: sum(bool(x.get(k)) for x in rows) for k in columns}
        )

    by = {
        k: summary([v for v in held if v["stratum"] == k])
        for k in sorted({w["stratum"] for w in held})
    }
    print(summary(held), flush=True)
    s.finish(
        "browser",
        t,
        b,
        board=meter,
        files=files,
        writing=runtime.DELTA,
        parameters=release.READING,
        reader=app,
        camera=raw["patch"],
        outputs=audit["outputs"],
        audit=digest,
        examples=obs,
        plans=dict(
            notice=NOTICE,
            question=MISSING,
            first=site.PRINTS,
            changed=prior.CHANGE,
            secondary=old.reader.OTHER,
            cross=prior.Q1,
        ),
        browser=version,
        payload=examples_hash,
        replays=summary(held),
        by=by,
        remote=0,
        restore_s=restore,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
