"""Map displayed boxes back to all original ink sites without using the labels."""

import sys
from zipfile import ZipFile
import numpy as np
from research.turn_memory import census, emit
from . import study as s, seal
from .study import c

PAGES = "sites.jsonl.gz"


def stored(pin):
    d = s.read("seal", pin)
    assert d["verified"]
    for f in d["files"]:
        s.file(d, f)
    return d, seal.runs(d["baseline"], d["measurements"])


class Surface:
    def __init__(self, photo, sites):
        self.page = np.zeros((photo.height, photo.width), bool)
        self.sites = sites
        edges = []
        for a in sites:
            if a.visible:
                h, w = a.ink.shape
                edges.append((a.x, a.y, a.x + w, a.y + h))
            else:
                i, j = a.center
                edges.append((i, j, i + 1, j + 1))
        self.bounds = np.array(edges).T

    def addresses(self, selected, check=False):
        if not len(selected):
            return []
        x, y, r, b = self.bounds
        left, top, _, _ = selected.min(0)
        _, _, right, bottom = selected.max(0)
        take = (x < right) & (y < bottom) & (r > left) & (b > top)
        mask = self.page
        for a, d, f, g in selected:
            mask[d:g, a:f] = True
        out = [int(j) for j in np.flatnonzero(take) if self.sites[j].mask(mask)]
        if check:
            independent = []
            # Count actual covered ink or center, including spaces, without a page mask.
            for j, site in enumerate(self.sites):
                if site.visible:
                    h, w = site.ink.shape
                    touches = (
                        (selected[:, 2] > site.x)
                        & (selected[:, 0] < site.x + w)
                        & (selected[:, 3] > site.y)
                        & (selected[:, 1] < site.y + h)
                    )
                    if not touches.any():
                        continue
                    hit = np.zeros((h, w), bool)
                    for a, d, f, g in selected[touches]:
                        hit[
                            max(0, d - site.y) : g - site.y,
                            max(0, a - site.x) : f - site.x,
                        ] = True
                    valid = int(site.ink[hit].sum()) * 2 >= int(site.ink.sum())
                else:
                    u, v = site.center
                    valid = any(a <= u < f and d <= v < g for a, d, f, g in selected)
                if valid:
                    independent.append(j)
            assert out == independent
        mask[top:bottom, left:right] = False
        return out


def map_one(x, y, observed, surface, check=False):
    if x is None:
        return []
    if observed is None:
        return list(range(x, y))
    return surface.addresses(observed[x:y, :4], check)


def project(doc, panels, checks):
    printer = census.printing.Print("en")
    digital = seal.BookInput("trained")
    token = seal.lexicon()
    outputs = iter(s.rows(doc, seal.ROWS))
    nseen = 0
    with ZipFile(s.file(doc, seal.GLYPHS)) as saved:
        for arm in s.READERS:
            with seal.bundle(arm, panels[arm]) as archive:
                for mode in s.MEDIA:
                    t = iter(seal.rows(arm, panels[arm], mode))
                    count = sent = 0
                    hits = set()
                    official = mode != "substitute"
                    for u, donor, paper, qs in emit.cases(mode):
                        grid = surface = glyphs = page = None
                        if mode == "typed":
                            glyphs = digital.stream(paper).blind().visual.strip_labels()
                        elif paper is not None:
                            if official:
                                image, sites = printer.print(census.ink(u["story"]))
                                assert paper == census.printing.encode(image, "clean")
                                surface = Surface(image, sites)
                                page = image.convert("RGBA")
                            else:
                                with seal.Image.open(seal.BytesIO(paper)) as photo:
                                    page = photo.convert("RGBA")
                        for j, q in enumerate(qs):
                            r = next(t)
                            chosen = next(outputs)
                            assert (arm, mode, u["index"], j) == (
                                chosen["arm"],
                                chosen["mode"],
                                chosen["index"],
                                chosen["turn"],
                            )
                            assert (
                                u["index"],
                                j,
                                r["media"],
                                r["failure"],
                                r.get("trace"),
                                r.get("original"),
                                r.get("display"),
                                r["query"],
                            ) == (
                                r["index"],
                                r["turn"],
                                chosen["key"],
                                chosen["failure"],
                                chosen["trace"],
                                chosen["actual"],
                                chosen["display"],
                                c.digest(q),
                            )
                            count += 1
                            addresses = extents = []
                            if r["failure"] is None:
                                if glyphs is None and grid is None:
                                    raw = archive.read(r["optical"])
                                    assert c.digest(raw) == r["optical"]
                                    grid = np.frombuffer(raw, "<i4").reshape(r["n"], 6)
                                i, h = chosen["start"], chosen["stop"]
                                ink = seal.stamps(page, grid, i, h, glyphs)
                                packet = saved.read(chosen["glyphs"])
                                assert c.digest(packet) == chosen["glyphs"]
                                viewed = seal.Carrier.receive(token, packet)
                                assert (
                                    viewed.ink == ink
                                    and not viewed.corrections
                                    and 0 < len(ink) <= 256
                                )
                                nseen += 1
                                sent += len(ink)
                                if official:
                                    check = r["domain"] not in hits
                                    hits.add(r["domain"])
                                    addresses = map_one(i, h, grid, surface, check)
                                    extents = map_one(
                                        r["start"], r["stop"], grid, surface, check
                                    )
                            if official:
                                yield dict(
                                    index=u["index"],
                                    turn=j,
                                    arm=arm,
                                    mode=mode,
                                    interval=addresses,
                                    quotation=extents,
                                    glyphs=chosen.get("glyphs"),
                                    output=chosen["actual"],
                                    count=chosen.get("stop", 0)
                                    - chosen.get("start", 0),
                                )
                    assert next(t, None) is None and count == 7983
                    assert sent == doc["marking"][arm][mode]["counts"]["marked"]
                    checks[arm + "/" + mode] = dict(
                        packets=doc["marking"][arm][mode]["counts"]["committed"],
                        marks=sent,
                        domains=len(hits),
                    )
                    print(arm, mode, count, sent, flush=True)
    assert next(outputs, None) is None
    assert nseen == sum(item["packets"] for item in checks.values())


def main(pin):
    t, b = s.begin(
        "project",
        s.path("seal"),
        s.R / "project.py",
        s.R / "seal.py",
        "research/answer_transfer/printer.py",
        "research/visual_reading/reserve.py",
    )
    doc, panels = stored(pin)
    checks = {}
    files = {PAGES: c.rows(s.W / PAGES, project(doc, panels, checks))}
    s.finish("project", t, b, seal=pin, checks=checks, files=files, verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
