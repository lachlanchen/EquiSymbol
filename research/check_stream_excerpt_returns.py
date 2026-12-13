"""Compare untouched browser downloads, with and without exact free-standing letter outlines."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

from radial.stream_visible import Visible, PIN as OUTLINES
from research.check_stream_excerpt_browser import sample, checked, test, unpack
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

PUBLIC = checked.main.OUT
FOLDER = checked.main.HERE / "browser"


def join_fragments(joint, page):
    """Here all source photographs have 64px sides, all scalar/byte tiles 32px."""
    spelling = joint.alphabet.spelling
    block = bytearray()
    cells = []
    for g in page.cells:
        if (g.width, g.height) == (32, 32):
            block.extend(spelling.read(g.rgba))
        else:
            assert (g.width, g.height) == (64, 64)
            cells.extend(spelling.render(bytes(block)).cells)
            block.clear()
            cells.append(g)
    cells.extend(spelling.render(bytes(block)).cells)
    return test.Folio(tuple(cells))


def check(pin):
    start = perf_counter()
    unit = test.cpu()
    release = PUBLIC / "browser.json"
    dest = PUBLIC / "download.json"
    assert pin and sha(release) == pin and not dest.exists()
    report = read(release)
    for files, folder in [(report["assets"], FOLDER), (report["bindings"], Path("."))]:
        for k, v in files.items():
            assert sha(folder / k) == v
    picks, cases = sample(report["recount"])
    assert picks == report["picks"]
    joint = test.native()
    display = Visible.load(joint)
    visits = {}
    pins = {}
    for arm in checked.WHICH:
        public, path = checked.native.locations(arm)
        pins[arm] = sha(public)
        name = "visits.jsonl.gz"
        visits[arm] = list(load_rows(path / name, read(public)["assets"][name]))
    stats = {}
    rows = []
    for policy in ("standard", "path"):
        total = Counter()
        for i, _, reference in cases:
            for arm, (case, old) in reference.items():
                (rec,) = (
                    x
                    for x in report["records"]
                    if (x["ordinal"], x["author"], x["policy"]) == (i, arm, policy)
                )
                d = dict(
                    policy=policy, arm=arm, index=i, old_article=visits[arm][i]["record"] is not None
                )
                total["requests"] += 1
                assert rec["card_grade"] == case["grade"]["main"]
                if rec["wire"] is None:
                    assert rec["stop"] == "missing_article"
                    rows.append(dict(d, delivered=False))
                    total["refused"] += 1
                    if not d["old_article"]:
                        total["also_no_article"] += 1
                    continue
                name = f"{i}-{arm}-{policy}"
                blob = (FOLDER / (name + ".eqg")).read_bytes()
                assert test.fingerprint(blob) == rec["wire"] == report["assets"][name + ".eqg"]
                shown = joint.read(test.loads(blob, joint)).cells
                restored = display.eyes.project(joint, shown).reading
                plain = joint.read(joint.encode(restored)).cells
                inverse = display.eyes.display(joint, plain).fingerprint == shown.fingerprint
                exact = plain.fingerprint == old["pixels"]
                letters = sum(
                    a.digest != b.digest for a, b in zip(shown.cells, plain.cells, strict=True)
                )
                pictures = [c.digest for c in plain.cells if c.text is None]
                historical = pictures == old["images"]
                if exact:
                    assert historical and sha256_packet(joint, plain) == old["packet"]
                if policy == "path":
                    page = unpack((FOLDER / (name + ".html")).read_bytes())
                    assert join_fragments(joint, page).fingerprint == plain.fingerprint
                    total["before_join"] += len(page)
                    total["after_join"] += len(plain)
                    total["html"] += 1
                rows.append(
                    dict(
                        d,
                        delivered=True,
                        wire_matches=rec["same_as_gpu"]["packet"],
                        display_invertible=inverse,
                        outline_positions=letters,
                        canonical_matches=exact,
                        picture_addresses_match=historical,
                        pictures=len(pictures),
                        length=len(plain),
                    )
                )
                total.update(
                    delivered=1,
                    wire_equal=int(rec["same_as_gpu"]["packet"]),
                    canonical_equal=int(exact),
                    inverted=int(inverse),
                    pictures=len(pictures),
                    same_pictures=int(historical),
                    outlines=letters,
                )
        stats[policy] = dict(total)
    assert len(rows) == len(report["records"])
    write(
        dest,
        dict(
            browser=pin,
            outline_index=OUTLINES,
            visits=pins,
            groups=stats,
            rows=rows,
            cost=test.receipt(unit, start),
            code=sha("research/check_stream_excerpt_returns.py"),
        ),
    )
    print(sha(dest), stats)


def sha256_packet(joint, folio):
    return test.fingerprint(test.dumps(joint.encode(folio)))


if __name__ == "__main__":
    check(*sys.argv[1:])
