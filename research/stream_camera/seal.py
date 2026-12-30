"""Require a complete response history before any reference or DOM join."""

from collections import Counter
from io import BytesIO
import math
import sys
from zipfile import ZipFile

from PIL import Image
import numpy as np
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.document_eye.pages import photo
from . import study as s, emit as e
from .study import c


def crop(im, boxes):
    return Folio(tuple(Glyph.from_image(im.crop(rec)) for rec in boxes))


def bounds(data, count, picture):
    out = np.frombuffer(data, dtype="<i4").reshape(count, 4)
    a, b, x, y = out.T
    assert np.all(
        (a >= 0)
        & (a < x)
        & (x <= picture.width)
        & (b >= 0)
        & (b < y)
        & (y <= picture.height)
    )
    return out.tolist()


class Packets:
    def __init__(self, z):
        self.z = z
        self.keys = set()
        self.n = Counter()

    def __call__(self, sha):
        raw = self.z.read(sha)
        assert c.digest(raw) == sha
        self.keys.add(sha)
        return raw

    def check(self, memo, key, display):
        tag = memo[key]
        raw = self(tag["sha"])
        p = Carrier.receive(lexicon(), raw)
        assert (
            not p.corrections
            and 0 < len(p.ink) == tag["marks"]
            and len(p.unidentified) == tag["unknown"]
        )
        assert (None if p.unidentified else "".join(p.characters)) == tag["text"]
        self.n[key + "_glyphs"] += len(p.ink)
        self.n[key + "_unknown"] += len(p.unidentified)
        if display:
            with Image.open(BytesIO(self(tag["image"]))) as page:
                assert (
                    page.format == "PNG"
                    and print_run.recover(page, tag["boxes"]) == p.ink
                )
            self.n["answered_pixels"] += 1
        return p.ink

    def one(self, answer, source, q, trial, turn, bank):
        assert answer["seconds"] >= 0 and answer["stop"] in ("unavailable", "complete")
        self.n[answer["stop"]] += 1
        if answer["stop"] == "unavailable":
            assert isinstance(answer["message"], str)
            return
        assert answer["turn"] == turn and (turn == 2 or not answer["previous"])
        assert math.isfinite(answer["probability"]) and 0 <= answer["probability"] <= 1
        pic = trial != "clean"
        query_pic = trial in ("stream", "displaced")
        page = self.check(answer, "page", False)
        query = self.check(answer, "question", False)
        visible = self.check(answer, "answer", True)
        raw = self.check(answer, "original", True)
        assert len(query) <= 256 and len(page) <= 4096
        assert pic == (answer["cuts"] is not None)
        assert query_pic == (answer["query_cuts"] is not None)
        if query_pic:
            bounds(self(answer["query_cuts"]), len(query), photo(q))
        if pic:
            image = photo(source)
            boxes = bounds(self(answer["cuts"]), len(page), image)
        i, j, w = map(answer.get, ("start", "end", "word"))
        if w is not None:
            assert (
                isinstance(w, int)
                and not isinstance(w, bool)
                and 0 <= w < 8
                and i is j is answer["boxes"] is None
            )
            assert (
                raw == visible
                and bank[w] == answer["answer"]["sha"] == answer["original"]["sha"]
            )
            self.n["learned"] += 1
        else:
            assert (
                0 <= i < j <= len(page)
                and page.cells[i:j] == visible.cells
                and len(raw) == j - i
            )
            if pic:
                assert answer["boxes"] == boxes[i:j]
                assert raw == crop(image, boxes[i:j])
                self.n["checked_cuts"] += j - i
            else:
                assert answer["boxes"] is None
                assert raw == visible
            self.n["quoted"] += 1

    def run(self, request, reply, bank):
        row, view, arm, source, queries = request
        assert (row["id"], view, arm, row["ordinal"]) == (
            reply["id"],
            reply["view"],
            reply["arm"],
            reply["position"],
        )
        assert (
            e.stamp(source) == reply["source"]
            and list(map(e.stamp, queries)) == reply["questions"]
        )
        assert len(queries) == len(reply["events"]) == 2
        assert reply["seconds"] >= reply["open_seconds"] >= 0
        last = None
        for turn, (answer, q) in enumerate(
            zip(reply["events"], queries, strict=True), 1
        ):
            self.one(answer, source, q, arm, turn, bank)
            if last is not None:
                if last["stop"] != "complete":
                    assert answer["stop"] != "complete"
                if arm != "region" and answer["stop"] == "complete":
                    assert (
                        last["cuts"] == answer["cuts"]
                        and last["page"] == answer["page"]
                    )
            last = answer
        self.n["sessions"] += 1


def bank():
    return c.read(e.ROOT / "reader.json", e.p.ROOT)["weights"]["bank"]


def main(pin):
    t, b = s.begin(
        "seal", s.R / "seal.py", s.R / "emit.py", c.check(s.path("read"), pin)
    )
    reply = s.read("read", pin)
    assert reply["model"] == e.p.ROOT and reply["camera"] == e.app.LINE
    feed, roster = e.request_set(reply["render"])
    with ZipFile(s.file(reply, e.MEDIA)) as z:
        verify = Packets(z)
        register = bank()
        for request, record in zip(feed, s.rows(reply, e.LOG), strict=True):
            verify.run(request, record, register)
        assert (
            set(z.namelist()) == verify.keys
            and len(z.infolist()) == len(verify.keys) == reply["blobs"]
        )
    totals = verify.n
    assert totals["sessions"] == 9 * roster["pages"]
    assert totals["sessions"] * 2 == totals["complete"] + totals["unavailable"]
    assert totals["answered_pixels"] == totals["complete"] * 2
    assert totals["learned"] + totals["quoted"] == totals["complete"]
    for k, v in reply["counts"].items():
        assert totals[k] == v
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        render=reply["render"],
        counts=totals,
        blobs=len(verify.keys),
        verified=True,
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
