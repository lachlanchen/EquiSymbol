"""Exercise the authenticated loopback desk at two sizes, using the live reader."""

from base64 import b64decode

from radial.stream_folio import png
from equisymbol.paired_stream import PairedStrip
from . import cases, study as s


def run(pg):
    with pg.expect_response(lambda r: r.url.endswith("/read")) as response:
        pg.locator("#run").click()
    pg.locator("#run:enabled").wait_for()
    value = response.value.json()
    if "error" in value:
        raise ValueError(value["error"])
    return value


def file(pg, key, name, raw, kind="application/octet-stream"):
    pg.locator("#" + key + " input").set_input_files(
        dict(name=name, mimeType=kind, buffer=raw)
    )
    pg.locator("#" + key + " .file").wait_for()


def capture(pg, output, name):
    pg.locator("#lang").scroll_into_view_if_needed()
    assert pg.evaluate(
        "document.documentElement.clientWidth>=document.documentElement.scrollWidth"
    )
    output[name + ".png"] = pg.screenshot(full_page=True, animations="disabled")


def save(pg, slot, data):
    with pg.expect_download() as task:
        pg.locator(slot + " .controls button").first.click()
    actual = task.value.path().read_bytes()
    assert actual == b64decode(data["packet"], validate=True)
    assert (
        s.c.digest(actual) == data["sha"]
        and len(PairedStrip.loads(actual)) == data["cells"]
    )
    return actual


def show(pg, label, out, signs):
    pg.click("#sample")
    pg.locator("#p .file img").wait_for()
    value = run(pg)
    pg.locator("#location canvas").wait_for()
    entry = value["trace"]
    assert entry["picture"] and entry["bounds"]
    for name, key in (
        ("source", "-source"),
        ("answer", ""),
        ("question", "-question"),
        ("citation", "-citation"),
    ):
        expected = s.prior(s.MAP, "desktop-columns" + key + ".eqr")
        raw = b64decode(value[name]["packet"])
        assert PairedStrip.loads(raw) == PairedStrip.loads(expected)
        if label == "desktop":
            out["sample-" + name + ".eqr"] = raw
    x = save(pg, "#result", value["answer"])
    y = save(pg, "#inspect", value["citation"])
    capture(pg, out, label + "-page")
    pg.click('[data-stream="source"]')
    a, b = entry["bounds"]
    assert pg.locator("#from").input_value() == str(a + 1) and pg.locator(
        "#to"
    ).input_value() == str(b)
    pg.locator("#use").click()
    pg.locator("#pick .accent").wait_for()
    pg.click("#lang")
    selected = save(pg, "#pick", value["citation"])
    assert selected == y
    pg.click("#pick .accent")
    pg.locator('[data-mode="read"]').click()
    page = run(pg)
    assert b64decode(page["source"]["packet"]) == y
    pg.click("#clear")
    file(pg, "p", "answer.eqr", x)
    restored = run(pg)
    assert b64decode(restored["source"]["packet"]) == x
    pg.click("#lang")
    pg.click("#clear")
    pg.locator('[data-mode="answer"]').click()
    pg.locator("#p-text").fill(cases.MESSAGE)
    pg.locator("#symbols summary").click()
    pg.set_input_files(
        "#draw",
        [
            dict(name="ink%d.png" % j, mimeType="image/png", buffer=png(v.original()))
            for j, v in enumerate(s.drawings())
        ],
    )
    pg.locator("#thumbs img").nth(1).wait_for()
    assert pg.is_checked("#temporary")
    pg.locator("#q-text").fill(cases.ASK[0])
    q = run(pg)
    note = signs["north"][0]
    assert q["source"]["sha"] == note["page"]
    assert (
        q["trace"]["reply_sha256"] == note["ink"]
        and q["trace"]["citation_sha256"] == note["crop"]
    )
    if q["answer"]:
        for name in ("source", "question", "answer", "citation"):
            doc = q[name]
            out[label + "-unlisted-" + name + ".eqr"] = b64decode(doc["packet"])
            out[label + "-unlisted-" + name + ".png"] = b64decode(doc["original"])
    capture(pg, out, label + "-unlisted")
    pg.click("#clear")
    pg.locator('[data-mode="read"]').click()
    pg.locator("#p-text").fill(cases.SAMPLE)
    sample = run(pg)
    assert b64decode(sample["source"]["packet"]) == out["typed.eqr"]
    assert sample["trace"]["typing"]["page"]["outlined"] > 0
    pg.locator("#result .mini").first.wait_for()
    assert save(pg, "#result", sample["source"]) == out["typed.eqr"]
    capture(pg, out, label + "-typed")
    return dict(
        unnamed=sample["source"]["anonymous"],
        reply=entry["reply_sha256"],
        citation=entry["citation_sha256"],
        bounds=entry["bounds"],
        question=entry["question_sha256"],
        input=entry["input_sha256"],
        screen=pg.viewport_size,
        temporary=note["ink"],
        glyphs=q["trace"]["writing"]["glyphs"],
        reused=[page["source"]["sha"], restored["source"]["sha"]],
    )
