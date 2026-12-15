"""Browser rendering of complete questions, with no separate title highlighting."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from playwright.sync_api import sync_playwright

from research.line_context import screens
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from . import panel
from .questions import PUBLIC, PRIVATE

SCREEN = PUBLIC / "images.json"
Z = PRIVATE / "images.zip"
FACES = {
    "sans": ("Liberation Sans", screens.ROOT / "truetype/liberation/LiberationSans-Regular.ttf", 0, 24),
    "mono": screens.FONTS["mono"],
}
STYLE = screens.STYLE.replace(
    "</style>",
    """section.sans{font-size:24px;font-family:'Liberation Sans','Noto Sans CJK SC',sans-serif;line-height:38px}
</style>""",
)


def files():
    return {
        str(p): sha(p)
        for p in [
            __file__,
            panel.__file__,
            screens.__file__,
            screens.GB,
            screens.data.FONTS["regular"][1],
            *(v[1] for v in FACES.values()),
        ]
    }


def originals(pin):
    if not __debug__ or sha(panel.DESIGN) != pin:
        raise ValueError("title seal")
    book = read(panel.DESIGN)
    assert book["private"] == sha(panel.CLAIMS) and book["code"] == sha(panel.__file__)
    rows = read(panel.CLAIMS)
    assert [r["record"] for r in rows] == book["cases"] and len(rows) == 384
    for r in rows:
        assert r["record"]["question"] == panel.h(r["text"])
        assert r["record"]["target"] == panel.h(r["text"][r["left"] : r["right"]])
    return rows


def pages(pin):
    if not __debug__ or sha(SCREEN) != pin or read(SCREEN)["zip"] != sha(Z):
        raise ValueError("screen seal")
    with ZipFile(Z) as fp:
        for e in read(SCREEN)["cases"]:
            bits = fp.read(e["png"] + ".png")
            assert sha256(bits).hexdigest() == e["png"]
            yield e, bits


def main(pin):
    t = perf_counter()
    root = cpu()
    if SCREEN.exists() or Z.exists():
        raise FileExistsError("immutable capture")
    inputs = files()
    titles = originals(pin)
    seq = [(row["record"]["rank"], row["text"], f) for row in titles for f in FACES]
    fallback = screens.supported(*screens.data.FONTS["regular"][1:3])
    mono = screens.supported(screens.GB, 0)
    support = {
        k: screens.supported(f, i) | fallback | (mono if k == "mono" else set())
        for k, (_, f, i, _) in FACES.items()
    }
    members = set()
    records = []
    fonts = {k: Counter() for k in FACES}
    missing = Counter()
    traffic = []
    temp = Z.with_suffix(".working")
    # The original helper also checks the CSS pixel size against the face table.
    screens.FONTS.update(FACES)
    with sync_playwright() as pw, ZipFile(temp, "w") as fp:
        b = pw.chromium.launch(headless=True, args=["--disable-gpu", "--disable-background-networking"])
        info = dict(chromium=b.version, playwright=version("playwright"))
        try:
            ctx = b.new_context(
                viewport=dict(width=824, height=960), device_scale_factor=1, offline=True
            )
            ui = ctx.new_page()
            ui.on("request", lambda req: traffic.append(req.resource_type))
            ui.set_content(STYLE)
            conn = ctx.new_cdp_session(ui)
            conn.send("DOM.enable")
            conn.send("CSS.enable")
            for start in range(0, len(seq), 8):
                for rank, text, face, bits, actual, height in screens.captures(
                    ui, conn, seq[start : start + 8]
                ):
                    key = sha256(bits).hexdigest()
                    if key not in members:
                        fp.writestr(ZipInfo(key + ".png"), bits)
                        members.add(key)
                    for font in actual:
                        fonts[face][font["familyName"]] += font["glyphCount"]
                    gaps = sum(ord(c) not in support[face] for c in text)
                    missing[face] += gaps
                    records.append(
                        dict(rank=rank, face=face, png=key, height=height, fonts=actual, gaps=gaps)
                    )
                if start % 128 == 0:
                    print("pictures", len(records), flush=True)
            ctx.close()
        finally:
            b.close()
    assert not traffic and files() == inputs and len(records) == len(seq)
    with ZipFile(temp) as fp:
        assert len(fp.namelist()) == len(members) and fp.testzip() is None
        for key in members:
            assert sha256(fp.read(key + ".png")).hexdigest() == key
    time = receipt(root, t)
    assert time["seconds"] < 1800 and time["swap_bytes"] == 0
    temp.rename(Z)
    write(
        SCREEN,
        dict(
            inputs=inputs,
            source=pin,
            zip=sha(Z),
            distinct=len(members),
            browser=info,
            traffic=traffic,
            fonts=fonts,
            uncovered=missing,
            cases=records,
            cost=time,
        ),
    )
    print(sha(SCREEN), len(records), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
