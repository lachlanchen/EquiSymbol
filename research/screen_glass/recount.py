"""Rebuild every score from the emitted strips, without the production grader."""

from io import BytesIO
from zipfile import ZipFile
from collections import defaultdict
import sys
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import print_run
from . import study as g, panels, glass, seal
from .study import c


def paints(view, renderer, text, entry, expected):
    q = entry["text"]
    left, right = entry["left"], entry["right"]
    if view != "reference":
        assert renderer.open(view, text, q) == expected
        other = renderer.erase((left, right))
        regular, hidden = map(glass.read, (expected, other))
        from PIL.ImageChops import difference, lighter

        from PIL.ImageOps import invert

        difference_image = difference(regular, hidden)
        # The Chromium run can antialias in colour. Preserve any changed channel.
        red, green, blue = difference_image.split()
        visible = lighter(red, lighter(green, blue)).point(lambda x: 255 if x else 0)
        painted = Image.new("RGB", regular.size)
        painted.paste(invert(regular), (0, 0), visible)
        return c.digest(painted.tobytes()), c.digest(difference_image.tobytes())
    # Recreate the proportional printer without its address helper.
    from research.twin_print.draw import tile

    source = glass.read(expected)
    acc = Image.new("RGB", source.size)
    x = y = 0
    for i, ch in enumerate("資料：" + text):
        shape = tile(ch, "proportional")
        if x + shape.width > 1024:
            x = 0
            y += 32
        if left + 3 <= i < right + 3:
            acc.paste(Image.fromarray(255 - np.array(shape)), (x, y))
        x += shape.width
    return (c.digest(acc.tobytes()),) * 2


def recover(path, page, r):
    if not r["png"]:
        return None
    d = r["response"]
    raw = path.read(r["png"] + ".png")
    assert c.digest(raw) == r["png"]
    with Image.open(BytesIO(raw)) as screen:
        parts = print_run.recover(screen, d["places"])
    out = Image.new("RGB", page.size)
    lft, rt = d["span"]
    for loc, patch in zip(d["passage"][lft:rt], parts.cells, strict=True):
        rgb = patch.pixels()[:, :, :3]
        assert rgb.tobytes() == page.crop(loc).tobytes()
        out.paste(Image.fromarray(255 - rgb), tuple(loc))
    return c.digest(out.tobytes())


def retest(source, report, panels_data, meta):
    cases = list(c.consume(g.W / "addresses.gz", meta["files"]["addresses.gz"]))
    groups = defaultdict(dict)
    # Flat answer decisions from delivered PNGs, before re-opening the labels.
    for arm, pin in source["outputs"].items():
        rec = g.read(arm, pin)
        with ZipFile(
            c.check(g.W / arm / "outputs.zip", rec["files"]["outputs.zip"])
        ) as outs, ZipFile(
            c.check(panels.ROOT / "photos.zip", panels_data["files"]["photos.zip"])
        ) as photos:
            for r in seal.rows(arm, rec):
                row = groups[r["i"], r["j"], r["view"]]
                key = arm if r["mode"] == "source" else arm + "_erased"
                assert key not in row
                if arm == "plane":
                    q = r["response"]
                    ok = (
                        q["status"] in ("stop", "close")
                        and q["defined"]
                        and q["unknown"] == 0
                    )
                    row[key] = "".join(q["text"].split()) if ok else None
                else:
                    row[key] = recover(outs, seal.image(photos, r["source"]), r)
    allhits = defaultdict(dict)
    scanned = 0
    comparisons, affected, changed = 0, 0, 0
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", panels_data["files"]["photos.zip"])
    ) as photos, glass.browser() as (renderer, info):
        assert info == panels_data["renderer"]
        for r in c.consume(g.W / "grades.gz", report["rows"]):
            i, j, v = [r[k] for k in ("i", "j", "view")]
            reference = cases[i]
            text = reference["p"]
            entry = reference["questions"][j]
            label = "".join(text[entry["left"] : entry["right"]].split())
            target, alternate = paints(
                v, renderer, text, entry, photos.read(r["source"]["source"] + ".png")
            )
            decisions = groups.pop((i, j, v))
            assert decisions.keys() == r["verdict"].keys()
            for k, pred in decisions.items():
                value = pred == (label if k == "plane" else target)
                assert value == r["verdict"][k]["correct"]
                if k != "plane":
                    comparisons += 1
                    affected += int(target != alternate)
                    changed += int(value != (pred == alternate))
                allhits[k, v][(i, j)] = int(value)
                scanned += 1
    assert not groups and scanned == source["documents"] * 26
    return (
        scanned,
        allhits,
        dict(comparisons=comparisons, affected=affected, changed=changed),
    )


def compare(allhits, r):
    n = r["documents"]
    full = {}
    for arm, totals in r["totals"].items():
        both = []
        for face in g.VIEWS:
            h = allhits.get((arm, face))
            if not h:
                assert face == "reference" and arm.endswith("erased")
                continue
            values = np.array([h[i, 0] * h[i, 1] for i in range(n)])
            assert sum(h.values()) == totals["views"][face]["correct"]
            assert values.sum() == totals["views"][face]["pairs"]
            if face != "reference":
                both.append(values)
            full[arm, face] = values
        joint = both[0] * both[1]
        assert joint.sum() == totals["success"]
        full[arm, "screens"] = joint
    rng = np.random.Generator(np.random.PCG64(g.BOOT))
    frequencies = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for i in range(10000)]
    )
    verified = 0
    for other, setups in r["difference"].items():
        for k, q in setups.items():
            delta = full["adapted", k] - full[other, k]
            assert (
                int((delta < 0).sum()) == q["loss"]
                and int((delta > 0).sum()) == q["gain"]
            )
            interval = np.percentile((frequencies @ delta) / n, [2.5, 97.5])
            assert (
                np.max(np.abs(interval - np.asarray(q["interval"]))) < 1e-12
                and q["mean"] == delta.mean()
            )
            verified += 1
    assert verified == 8
    erased = sum(
        sum(allhits["adapted_erased", face].values()) for face in ("sans", "ming")
    )
    solved = bool(
        full["adapted", "screens"].sum() * 4 >= n
        and r["difference"]["basic"]["screens"]["interval"][0] > 0
        and erased * 5 <= n
        and (full["adapted", "reference"] - full["basic", "reference"]).sum() * 20 >= -n
    )
    assert r["supported"] == solved and r["parity"] == (
        solved and r["difference"]["plane"]["screens"]["interval"][0] > -0.05
    )
    return verified


def main(pin):
    t, b = g.begin(
        "recount",
        g.R / "recount.py",
        g.R / "glass.py",
        g.R / "collect.py",
        g.R / "seal.py",
        g.receipt("result"),
    )
    report = g.read("result", pin)
    source = g.read("seal", report["seal"])
    data = g.read("panels", source["panel"])
    meta = g.read("reservation", data["reservation"])
    n, hits, sensitivity = retest(source, report, data, meta)
    verified = compare(hits, report)
    g.publish(
        "recount",
        t,
        b,
        result=pin,
        responses=n,
        shading=sensitivity,
        intervals=verified,
        supported=report["supported"],
        parity=report["parity"],
        matched=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
