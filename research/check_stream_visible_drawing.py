"""Compare visual decoding and plain reading on the same real single drawings."""

import sys
import tempfile
from pathlib import Path
from time import perf_counter

import orjson
from playwright.sync_api import expect, sync_playwright

from research import check_stream_drawing_desk as test


class Page:
    def __init__(self, live, policy):
        self.live = live
        self.policy = policy
        self.responses = []
        live.on("response", self.on_response)

    def close(self):
        self.live.remove_listener("response", self.on_response)

    def on_response(self, response):
        if response.url == test.URL + "/api/glyph":
            self.responses.append(response)

    def __getattr__(self, k):
        return getattr(self.live, k)

    def goto(self, url):
        self.live.goto(url + "&ink=" + self.policy)
        expect(self.live.locator("#markPolicy")).to_have_value(self.policy)

    def last(self):
        for r in reversed(self.responses):
            data = r.request.post_data_json
            if data.get("op") == "generate":
                return data, list(map(orjson.loads, r.body().splitlines()))
        raise ValueError("Did not see the original model request")


def audit(pg, wire, row, joint):
    request, events = pg.last()
    assert request["visible"] == pg.policy
    marks = [e for e in events if e["event"] == "marks"]
    r = events[-1]
    assert test.eqg(r["output"]) == wire
    if not row["linked"]:
        assert not marks and r.get("menu") is None and row["unchanged"]
        return 0, 0
    menu, decisions = r["menu"], r["trace"]["decisions"]
    assert menu["policy"] == pg.policy and len(marks) == len(decisions) > 0
    assert test.download(pg, "markFile", "before-text.eqg") == test.eqg(r["pre"])
    pre = joint.read(test.loads(test.eqg(r["pre"]), joint)).cells
    shown = []
    i = 0
    for n, (event, detail) in enumerate(zip(marks, decisions, strict=True)):
        assert event["step"] == n and event["boundary"] == detail["end"]
        for j, b in enumerate(detail["branches"]):
            f = menu["frames"][i]
            assert f["local"] == j and f["step"] == n and b["label"] == f["chosen"]
            assert (
                not f["edited"]
                and f["chosen"] == f["best_path" if pg.policy == "path" else "mass_winner"]
            )
            assert dict(f["options"])[b["label"]] == b["logp"]
            i += 1
            if b["label"] not in menu["boundaries"]:
                shown.append(b["label"])
                assert event["marks"][j] == menu["images"][b["label"]]
        assert detail["marks"] == len(event["marks"])
    assert len(menu["frames"]) == i and [c.digest for c in pre.cells] == shown
    assert menu["edited"] is False
    return i, len(shown)


def intervene(pg, wire):
    """Use the first real alternative beside the first illustrated step."""
    request, before = pg.last()
    old = before[-1]
    assert old["trace"]["decisions"]
    alt = pg.locator("#markOptions button").first
    expect(alt).to_be_visible()
    with pg.expect_response(test.URL + "/api/glyph") as change:
        alt.click()
    actual = change.value.request.post_data_json
    (choice,) = actual["choices"]
    new = orjson.loads(change.value.body().splitlines()[-1])
    assert new["event"] == "result" and new["menu"]["edited"]
    k = choice["at"]
    f = old["menu"]["frames"][k]
    assert old["trace"]["decisions"][f["step"]]["end"] == "picture"
    assert choice["prefix"] == f["prefix"] and f["chosen"] != choice["edge"]
    assert choice["edge"] in dict(f["options"]) and choice["edge"] in old["menu"]["images"]
    assert new["menu"]["frames"][:k] == old["menu"]["frames"][:k]
    assert new["menu"]["frames"][k]["chosen"] == choice["edge"]
    assert test.eqg(new["output"]) != wire
    fake = dict(actual, choices=[dict(choice, prefix="0" * 64)])
    rejected = pg.request.post(test.URL + "/api/glyph", data=fake)
    err = orjson.loads(rejected.body().splitlines()[-1])
    assert err["event"] == "error"
    with pg.expect_response(test.URL + "/api/glyph") as restore:
        pg.locator("#unpaint").click()
    again = orjson.loads(restore.value.body().splitlines()[-1])
    assert test.eqg(again["output"]) == wire and not again["menu"]["edited"]
    return dict(changed=True, step=f["step"], local=f["local"], rejected=True, undo=True)


def main(result, audit_pin, readings):
    t = perf_counter()
    job = test.cpu()
    private = test.questions.LOCAL / "visible-browser"
    public = test.questions.OUT / "visible-browser.json"
    assert __debug__ and not public.exists() and not private.exists()
    joint = test.native()
    group = list(test.records(result, audit_pin, readings))
    errors = []
    details = []
    edit = None
    with tempfile.TemporaryDirectory(dir=test.questions.LOCAL) as folder, sync_playwright() as pw:
        folder = Path(folder)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        live = browser.contexts[0].new_page()
        live.set_default_timeout(75000)
        live.on("pageerror", lambda e: errors.append(type(e).__name__))
        try:
            live.add_init_script(test.HOOK)
            for policy in ("path", "mass", ""):
                page = Page(live, policy)
                for key, lang, x, raw, source in group:
                    files = []
                    for mode in ("png", "eqg"):
                        data, row = test.check(page, key, lang, x, raw, source, joint, mode)
                        files.append(data)
                        frames, marks = audit(page, data, row, joint) if policy else (0, 0)
                        details.append(
                            dict(row, policy=policy or "ordinary", frames=frames, marks=marks)
                        )
                        print(
                            policy, key, lang, mode, row["stop"], frames, row["gpu_replay"], flush=True
                        )
                        if edit is None and key == "hit" and policy == "path":
                            edit = intervene(page, data)
                        if mode == "png" and lang == 0:
                            live.screenshot(
                                path=str(folder / f"{policy or 'standard'}-{key}.png"),
                                animations="disabled",
                            )
                    assert files[0] == files[1]
                page.close()
            assert not errors and len(details) == 36 and edit
            assert live.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
        finally:
            live.close()
        folder.rename(private)
    checked = [
        "radial/stream_drawing_book.py",
        "radial/stream_drawing_dialogue.py",
        "radial/stream_desk_precision.py",
        "radial/stream_drawing_desk.py",
        "radial/stream_desk.py",
        "radial/stream_visible_desk.py",
        "radial/stream_visible_law.py",
        "radial/stream_visible_decode.py",
        "radial/desk/index.html",
        "radial/desk/desk.js",
        "research/check_stream_absent_browser.py",
        "research/check_stream_drawing_desk.py",
        str(Path(__file__).relative_to(Path.cwd())),
    ]
    test.write(
        public,
        dict(
            score=result,
            recount=audit_pin,
            readings=readings,
            intervention=edit,
            files={p: test.sha(p) for p in checked},
            cases=details,
            receipts={p.name: test.sha(p) for p in sorted(private.iterdir())},
            cost=test.receipt(job, t),
        ),
    )
    print(test.sha(public))


if __name__ == "__main__":
    main(*sys.argv[1:])
