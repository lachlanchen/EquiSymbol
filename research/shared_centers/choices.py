"""Seal every arm against the exact same camera output before the assessment."""

from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from equisymbol.open_reading.observations import display_order, local_ink, tiles
from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_reader import Field
from equisymbol.phrase_runs import Lexicon
from equisymbol.visual_grid import Grid
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio
from research.open_reading import reader, course, emit, reserve as r, study as root

from . import fit, study as s
from .study import c

ARMS = ("published", *fit.ARMS)
INK = "answers.zip"
RAW = "decisions.jsonl.gz"


class Projector:
    def __init__(self, panel, doc, z):
        grid = Grid.load(root.file(panel, r.GRID), panel["files"][r.GRID])
        trie = c.read(root.file(doc, course.TRIE))
        self.rank = np.array(display_order(grid)[0], np.uint16)
        self.register = [grid.keys[k] if k else None for k in self.rank]
        self.bank = local_ink(tiles(grid))
        assert np.array_equal(
            self.bank, np.fromfile(root.file(doc, "features"), "<f4").reshape(-1, 384)
        )
        self.lex = Lexicon(trie["keys"], trie["scores"])
        self.cell = lexicon().alphabet.spelling.cell
        self.photos = z

    @lru_cache(maxsize=3)
    def picture(self, key):
        buf = self.photos.read(key + ".png")
        assert c.digest(buf) == key
        with Image.open(BytesIO(buf)) as im:
            return im.convert("RGBA")

    def field(self, rec, mode):
        p, q = rec["p"], rec["q"]
        assert p and q and rec["status"] == "chosen"
        marks = self.rank[q["keys"] + p["keys"]]
        size = np.array([[q["count"], p["count"]]], "<i4")
        assert len(marks) == int(size.sum()) <= 960
        part = self.lex.group(marks, size)
        length = int(part.lengths[0])
        assert length == rec["runs"]
        optics = self.bank[marks]
        if mode == "blind":
            optics = np.zeros_like(optics)
        return Field(
            torch.tensor(part.words[:, :length].astype("i4"), device="cuda"),
            torch.tensor(part.owners[None].astype("i4"), device="cuda"),
            torch.tensor(optics[None], device="cuda"),
            torch.tensor(course.layout(marks, int(size[0, 0]))[None], device="cuda")
            / 255,
            torch.tensor(size, device="cuda").long(),
        )

    def strip(self, rec, page, start, end):
        field = rec["p"]
        if rec["arm"] == "typed":
            observed = reading = Folio(
                tuple(map(self.cell, page["passage"][start:end]))
            )
        else:
            image = self.picture(page["photo"])
            cuts = field["cuts"][start:end]
            observed = Folio(
                tuple(Glyph.from_image(image.crop(tuple(args[:4]))) for args in cuts)
            )
            reading = Folio(
                tuple(
                    g if row[4] == 95 else self.cell(self.register[row[4]])
                    for g, row in zip(observed.cells, cuts, strict=True)
                )
            )
        ans = PairedStrip(observed, reading)
        text = "".join(lexicon().known(g) or "\ufffc" for g in ans.reading.cells)
        assert text == field["text"][start:end]
        return ans, text


@torch.inference_mode()
def answer(net, field, mode):
    if mode == "blind":
        assert not field.optics.any()
    scores = net(field).view(-1)
    best = int(scores.argmax())
    assert scores[best].isfinite()
    i, w = divmod(best, 96)
    i -= int(field.sizes[0, 0])
    j = i + w + 1
    assert 0 <= i < j <= int(field.sizes[0, 1])
    return i, j, float(scores.log_softmax(0)[best])


def restore(arms, original):
    term = root.read("reader", original)
    nets = {}
    for key in ARMS:
        if key == "published":
            state = term
            path = root.file(term, reader.WEIGHTS)
            net = reader.deep(32768)
        else:
            state = arms[key]
            path = s.file(state, state["weights"])
            net = fit.blank(key, 32768)
        net.load_state_dict(load_file(path), strict=True)
        assert fit.code(net) == state["terminal"]
        nets[key] = net.eval().cuda()
    return nets


def main(open_pin, shared, dense, blind):
    keys = dict(shared=shared, dense=dense, blind=blind)
    t, b = s.begin(
        "choices",
        s.R / "choices.py",
        *fit.SOURCE,
        c.check(root.path("outputs"), open_pin),
        *(c.check(s.path(k), v) for k, v in keys.items()),
        root.R / "reserve.py",
        root.R / "emit.py",
        "equisymbol/paired_stream.py",
        "equisymbol/open_reading/observations.py",
        *s.TILES,
        gpu=True,
    )
    board = s.energy.energy()
    torch.set_float32_matmul_precision("highest")
    arms = {k: s.read(k, v) for k, v in keys.items()}
    assert (
        {z["start"] for z in arms.values()}
        == {
            arms["shared"]["initial"],
        }
        == {arms["blind"]["initial"]}
    )
    assert all(
        z["parent"] == arms["shared"]["parent"]
        and z["schedule"] == arms["shared"]["schedule"]
        for z in arms.values()
    )
    release = root.read("outputs", open_pin)
    exp = root.read("export", release["export"])
    assert exp["reader"] == arms["shared"]["parent"]
    doc = root.read("course", arms["shared"]["course"])
    panel, rows, pages = emit.plan(exp)
    # No references, replacement cases or model-specific optical inputs.
    records = root.rows(release, emit.LOG)
    nets = restore(arms, exp["reader"])
    planned = [emit.address(p, i, m) for p in rows for m in s.FORMS for i in (0, 1)]
    saved = set()
    with ZipFile(root.file(panel, r.PAGES)) as images, ZipFile(s.W / INK, "x") as out:
        projection = Projector(panel, doc, images)

        def run():
            for index, (rec, case) in enumerate(zip(records, planned, strict=True)):
                assert all(rec[k] == v for k, v in case.items())
                selection = {}
                if rec["status"] == "chosen":
                    page = pages[case["seen"]]
                    for mode, net in nets.items():
                        field = projection.field(rec, mode)
                        start, end, mass = answer(net, field, mode)
                        pair, text = projection.strip(rec, page, start, end)
                        payload = pair.eqr
                        pin = c.digest(payload)
                        if pin not in saved:
                            out.writestr(ZipInfo(pin + ".eqr"), payload)
                            saved.add(pin)
                        selection[mode] = dict(
                            first=start,
                            end=end,
                            log_mass=mass,
                            packet=pin,
                            observed=pair.original.fingerprint,
                            reading=pair.reading.fingerprint,
                            text=c.digest(text),
                        )
                else:
                    assert rec["status"] == "unavailable"
                if (index + 1) % 96 == 0:
                    print("requests", index + 1, len(planned), len(saved), flush=True)
                yield dict(**case, choices=selection, status=rec["status"])

        files = {RAW: c.rows(s.W / RAW, run())}
    files[INK] = c.sha(s.W / INK)
    s.finish(
        "choices",
        t,
        b,
        board=board,
        outputs=open_pin,
        fitted=keys,
        precision="highest",
        files=files,
        total=len(planned),
        packets=len(saved),
        original=exp["reader"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
