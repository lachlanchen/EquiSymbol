"""New public package, no GPU, no private runtime assets at inference."""

from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from PIL import Image

from equisymbol.open_reading import bundle
from equisymbol.paired_stream import PairedStrip
from . import browser, emit, reserve as r, site, study as s
from .study import c
from tools import read_glyphs as tool


def main(pin):
    t, b = s.begin(
        "python",
        s.R / "python_check.py",
        s.R / "browser.py",
        "tools/read_glyphs.py",
        s.E / "local.cjs",
        c.check(s.path("browser"), pin),
    )
    response = s.read("browser", pin)
    staged = s.read("site", response["site"])
    model = s.read("export", staged["export"])
    score = s.read("score", staged["score"])
    roster, items, _ = emit.plan(model)
    out = s.read("outputs", score["outputs"])
    tagged = {(x["pid"], x["side"], x["arm"]): x for x in s.rows(out, emit.LOG)}
    m = s.file(model, bundle.MODEL)
    checks = []
    with TemporaryDirectory(dir=s.W) as dest, ZipFile(
        s.file(roster, r.PAGES)
    ) as images, ZipFile(s.file(out, emit.INK)) as raw:
        folder = Path(dest)
        sizes = {}
        for path in [
            *tool.ENGINE,
            tool.CODE / "local.cjs",
            tool.RELEASE,
            tool.ROOT / "tools" / "read_glyphs.py",
        ]:
            suffix = path.relative_to(tool.ROOT)
            dest = folder / suffix
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            assert c.sha(path) == c.sha(dest)
            sizes[str(suffix)] = dest.stat().st_size
        app = folder / "docs" / staged["spec"]["file"]
        app.parent.mkdir()
        app.hardlink_to(m)
        sizes[str(app.relative_to(folder))] = app.stat().st_size
        tick = perf_counter()
        with tool.Reader(release=tool.RELEASE, model_dir=app.parent) as reader:
            load = perf_counter() - tick
            for lang in s.LANG:
                p = next(x for x in items if x["lang"] == lang)
                for side, q in enumerate(p["items"]):
                    for arm in ("print", "typed"):
                        args = (
                            [
                                Image.open(BytesIO(images.read(k + ".png")))
                                for k in (p["photo"], q["png"])
                            ]
                            if arm == "print"
                            else [p["passage"], q["text"]]
                        )
                        rec = tagged[p["pid"], side, arm]
                        tick = perf_counter()
                        try:
                            ans = reader.read(*args)
                        except ValueError as e:
                            assert (
                                rec["status"] == "unavailable"
                                and str(e) == rec["error"]
                            )
                            checks.append(
                                dict(
                                    lang=lang,
                                    side=side,
                                    pid=p["pid"],
                                    arm=arm,
                                    unavailable=True,
                                )
                            )
                            continue
                        wall = perf_counter() - tick
                        assert ans.text == rec["answer"] and ans.record["bounds"] == [
                            rec["first"],
                            rec["end"],
                        ]
                        expect = PairedStrip.loads(raw.read(rec["packet"] + ".eqr"))
                        browser.same(PairedStrip.loads(ans.eqr), expect)
                        browser.same(
                            PairedStrip.loads(reader.read(ans.eqr).eqr), expect
                        )
                        checks.append(
                            dict(
                                lang=lang,
                                side=side,
                                pid=p["pid"],
                                arm=arm,
                                original=rec["source"],
                                reading=rec["view"],
                                seconds=wall,
                            )
                        )
            custom = browser.custom()
            browser.same(PairedStrip.loads(reader.read(custom.eqr).eqr), custom)
            try:
                reader.read(custom.eqr[:-8])
            except ValueError:
                pass
            else:
                raise AssertionError("Incomplete stream was accepted")
        process = []
        for lang, imageset in site.examples().items():
            for name, buf in imageset.items():
                (folder / (name + ".png")).write_bytes(buf)
            wanted = response["viewports"]["desktop"]["rows"]
            base = next(x for x in wanted if x.get("example") == lang)
            for action, argv in [
                ("choose", ["--page", "page.png", "--question", "question.png"]),
                ("reuse", ["--page", "choose/reading.eqr"]),
            ]:
                tick = perf_counter()
                run = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "tools/read_glyphs.py",
                        *argv,
                        "--out",
                        action,
                    ],
                    check=True,
                    timeout=60,
                    capture_output=True,
                    cwd=folder,
                )
                used = perf_counter() - tick
                rec = json.loads((folder / action / "record.json").read_bytes())
                assert (
                    run.stdout.decode() == base["actual"] + "\n"
                    and rec["text"] == base["actual"]
                )
                p = PairedStrip.loads((folder / action / "reading.eqr").read_bytes())
                assert (
                    p.original.fingerprint == base["original"]
                    and p.reading.fingerprint == base["reading"]
                )
                for k, name in (("source", "original"), ("view", "reading")):
                    key = "desktop-" + lang + "-" + k + ".png"
                    path = c.check(
                        s.A / "examples" / key, response["example_files"][key]
                    )
                    actual = Image.open(folder / action / (name + ".png")).convert(
                        "RGBA"
                    )
                    expect = Image.open(path).convert("RGBA")
                    assert (
                        actual.size == expect.size
                        and actual.tobytes() == expect.tobytes()
                    )
                process.append(
                    dict(lang=lang, route=action, time=used, eqr=rec["eqr_sha256"])
                )
            for name in ("choose", "reuse"):
                shutil.rmtree(folder / name)
    s.finish(
        "python",
        t,
        b,
        browser=pin,
        site=response["site"],
        model=response["model"],
        software=dict(
            python=sys.version.split()[0],
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
            pillow=Image.__version__,
        ),
        sizes=sizes,
        bytes=sum(sizes.values()),
        load_s=load,
        process=process,
        checks=checks,
        anonymous_pixels=True,
        truncated_refused=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
