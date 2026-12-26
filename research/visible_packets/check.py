"""Open the byte-level release in an offline browser and verify against Python."""

from __future__ import annotations

from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import random
import sys
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.sync_api import sync_playwright
from radial import stream_exchange
from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue.print_run import recover
from . import build


def fingerprint(data):
    return sha256(data).hexdigest()


def probe(api, value):
    return api.evaluate(
        """async b => {
        const packet=engine.b64(b), d=await engine.open(packet);
        const out=await engine.pack(d.cells.map(c=>c.letter??c));
        const y=await engine.open(out);
        let s="";
        for(let i=0;i<out.length;i+=2048)
          s+=String.fromCharCode(...out.slice(i,i+2048));
        return [d.sha,d.bank.length,d.cells.length,y.sha,btoa(s),d.addresses]
      }""",
        b64encode(value).decode(),
    )


def cases(rng):
    fixed = [
        "It's true. Don't split the glyphs. I'LL try; it’s important!",
        "𠮷・𡃁……水的甲骨文，篆文。⽔？\n🏺✅",
        "किताब 去哪？ 𒀭 𓃠 Σίγμα ภาษาไทย حقاً",
        "Привет мир. 서울의 ㄱ. 𐐨 ٣٤５ ℤ ǆ 合計",
        "a\u0300, é, e\u0301, \u200b  \u3000 \tX  Y",
        " \n\nA\r\nB\u00a0\u3000 \ufeffZ\u2066\t\n",
        "\ufeffNUL\x00x\u0085x\n",
        "\ufffc\ufffd <|assistant|> [MASK] 3.14159",
        "🌎Á\u200d️🏳️‍🌈\tß 𝕏/𓂀𐎀",
    ]
    for x in fixed:
        yield x
    choices = "".join(fixed)
    for _ in range(64):
        yield "".join(rng.choices(choices, k=rng.randrange(4, 70)))


def checks(api, folder, meta):
    bank = build.lexicon()
    counts = dict(answers=0, cells=0, drawings=0)
    for name, row in meta["browser"]["cases"].items():

        def read(key):
            return build.pinned(build.SAMPLES / key, meta["files"][key])

        raw = read(name + ".eqg")
        trace = json.loads(read(name + ".json"))["trace"]
        coords = trace.get("boxes", trace["answer"].get("boxes"))
        with Image.open(BytesIO(read(name + "-proof.png"))) as pic:
            original = recover(pic, coords)
        assert original.fingerprint == row["hash"]
        result = bank.read(stream_exchange.loads(raw, bank))
        assert original == result.cells.strip_labels() and not any(
            a or b for a, b in result.errors
        )
        first, n, k, second, blob, addresses = probe(api, raw)
        assert first == second == original.fingerprint
        assert addresses == list(result.addresses)
        assert (
            bank.read(stream_exchange.loads(b64decode(blob), bank)).cells.strip_labels()
            == original
        )
        counts["cells"] += k
        counts["answers"] += 1
        counts["drawings"] += n
    rng = random.Random(47202)
    count = 0
    for text in cases(rng):
        obj = bank.alphabet.spelling.render(text.encode()).strip_labels()
        ids = api.evaluate("s=>engine.bpe(s)", text)
        assert ids == list(bank.alphabet.encode(text)), (
            text,
            ids,
            bank.alphabet.encode(text),
        )
        a, n, k, t, b, addresses = probe(api, stream_exchange.dumps(bank.encode(obj)))
        assert (
            a == t == obj.fingerprint and addresses == ids and not n and k == len(text)
        )
        assert (
            bank.read(stream_exchange.loads(b64decode(b), bank)).cells.strip_labels()
            == obj
        )
        count += 1
    counts["unicode"] = count
    # Preserve transparent nonzero channels and equal-size black and white decorations.
    opaque = Glyph(30, 22, bytes([193, 27, 26, 0]) * 660)
    other = Glyph(32, 32, b"\xff\xff\xff\0" * 1024)
    one = Folio((other, opaque, other))
    raw = stream_exchange.dumps(bank.encode(one))
    a, n, k, t, blob, addresses = probe(api, raw)
    assert (
        n == 2 and k == 3 and a == t == one.fingerprint and addresses[0] == addresses[2]
    )
    assert (
        bank.read(stream_exchange.loads(b64decode(blob), bank)).cells.strip_labels()
        == one
    )
    counts["repeated_and_transparent"] = True
    rejected = []
    for i in (0, 10, 42, 77, 104, 108, 115, len(raw) - 1):
        damaged = bytearray(raw)
        damaged[i] ^= 1
        rejected.append(
            api.evaluate(
                """async x=>{try{await engine.open(engine.b64(x));return false;}catch(e){return true}}""",
                build.enc(damaged),
            )
        )
    assert all(rejected)
    counts["damaged_rejected"] = len(rejected)
    return counts


def visit(b, saved, href, meta):
    tab = b.new_page(
        viewport={"width": 1376, "height": 940}, locale="en-US", offline=True
    )
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.goto(href)
    tab.locator("body[data-ready]").wait_for(state="attached", timeout=22000)
    tab.set_default_timeout(12000)
    stats = checks(tab, saved, meta)

    def snap(name):
        assert not tab.locator("#error").is_visible()
        assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
        file = saved / (name + ".png")
        tab.screenshot(path=str(file), full_page=True)
        return fingerprint(file.read_bytes())

    images = {"desktop": snap("desktop")}
    tab.locator("#clip").click()
    tab.locator("#jump").click()
    tab.locator("#clip").click()
    tab.locator("#jump").click()
    tab.locator("#clip").click()
    assert tab.locator("#tray button").count() == 3
    with tab.expect_download() as ev:
        tab.locator("#export").click()
    exported = saved / "collection.eqg"
    ev.value.save_as(str(exported))
    joint = build.lexicon()
    water = joint.read(
        stream_exchange.loads((build.SAMPLES / "water.eqg").read_bytes(), joint)
    )
    indexes = [v[0] for v in water.objects]
    assert len(indexes) == 2
    ordered = Folio(tuple(water.cells.cells[i] for i in indexes + indexes[:1]))
    actual = joint.read(stream_exchange.loads(exported.read_bytes(), joint))
    assert actual.cells.strip_labels() == ordered
    tab.locator("#again").click()
    tab.locator("#demo").evaluate("(o)=>o.blur()")
    tab.locator("#stamp").filter(has_text="393 cells").wait_for()
    tab.locator("#file").set_input_files(exported)
    tab.locator("#stamp").filter(has_text="3 cells · 2 drawings").wait_for()
    tab.locator(".compose summary").click()
    query = "这三个字形中，哪些完全相同？"
    tab.locator("#entry").fill(query)
    tab.locator("#prepend").click()
    tab.locator("#caption").filter(has_text=query).wait_for(state="attached")
    with tab.expect_download() as ev:
        tab.locator("#save").click()
    example = saved / "mixed.eqg"
    ev.value.save_as(str(example))
    text = joint.alphabet.spelling.render(query.encode()).strip_labels()
    joined = joint.read(stream_exchange.loads(example.read_bytes(), joint))
    assert joined.cells.strip_labels() == Folio(text.cells + ordered.cells)
    tab.locator("#empty").click()
    tab.locator("#lang").click()
    tab.locator(".compose summary").click()
    tab.set_viewport_size({"width": 390, "height": 856})
    images["phone"] = snap("phone")
    assert not errors, errors
    tab.close()
    return dict(
        checks=stats,
        layout=images,
        selection=[*indexes, indexes[0]],
        source=water.cells.fingerprint,
        collection=ordered.fingerprint,
        mixed=joined.cells.fingerprint,
        files={f.name: fingerprint(f.read_bytes()) for f in saved.glob("*.eqg")},
    )


def main(directory):
    target = Path(directory)
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    meta = json.loads(build.pinned(build.BROWSER, build.DIGEST))
    with TemporaryDirectory() as t:
        path = Path(t) / "marks.html"
        build.write(path)
        assert path.read_bytes() == build.PAGE.read_bytes()
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            record = visit(b, target, build.PAGE.as_uri(), meta)
            record.update(browser=b.version)
        finally:
            b.close()
    inputs = [
        build.PAGE,
        build.BROWSER,
        *sorted(f for f in build.HOME.iterdir() if f.is_file()),
    ]
    record.update(
        sources={
            str(f.relative_to(build.ROOT)): fingerprint(f.read_bytes()) for f in inputs
        }
    )
    receipt = target / "inspection.json"
    receipt.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print(record["checks"], fingerprint(receipt.read_bytes()))


if __name__ == "__main__":
    main(*sys.argv[1:])
