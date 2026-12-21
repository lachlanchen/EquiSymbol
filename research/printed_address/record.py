"""One first-decision recording per admitted training question. No validation images."""

from zipfile import ZipFile
import sys
from time import perf_counter
import numpy as np
from research.visual_dialogue import common as c
from research.answer_region import study as old, source as photos, writer
from research.ink_prediction import study as inkstudy
from equisymbol.visual_dialogue import answer_region as r, ink
from . import source, study as s, fetch as f

PART = 128


def name(first):
    return f"training-{first:05d}"


def describe(row):
    return {key: row[key] for key in ("ordinal", "rgb", "grid", "print")}


def request(reader, image, row):
    q = photos.question(row["question"])
    if ink.visual_hash(q.picture()) != row["print"]:
        raise ValueError("Printed question changed")
    req = r.request(reader.proc, image, q)
    if len(req.planes) != 2:
        raise ValueError("Need image and printed question")
    return req


def occupancy(size, hw, box):
    y, x = r.axes(size, hw)
    left, top, right, bottom = box
    h, w = hw
    a = np.outer(
        np.bincount(y[top:bottom], minlength=h), np.bincount(x[left:right], minlength=w)
    )
    m = np.outer(np.bincount(y, minlength=h), np.bincount(x, minlength=w))
    if a.sum() != (right - left) * (bottom - top) or not np.all((a <= m) & (m > 0)):
        raise ValueError("Invalid box")
    return a / m


def part(reader, images, items, first, pin, code):
    key = name(first)
    raw = s.W / (key + ".bin")
    meta = s.W / (key + ".json")
    if meta.exists():
        obj = c.read(meta)
        if (
            obj["source"] != pin
            or obj["first"] != first
            or obj["code"] != code
            or obj["ink"] != s.INK
            or [x["request"] for x in obj["items"]] != [describe(v) for v in items]
        ):
            raise ValueError("Unrelated recording")
        c.check(raw, obj["sha"])
        return obj, c.sha(meta), True

    def run(handle):
        for row in items:
            started = perf_counter()
            image = source.member(images, row)
            req = request(reader, image, row)
            _, obs, hw = r.scan(reader.net, req, answer=False)
            if list(hw) != row["grid"] or not np.isfinite(obs).all():
                raise ValueError("Invalid site observations")
            data = obs.astype("<f2", copy=False).tobytes()
            notes.append(
                dict(
                    request=describe(row),
                    observation=c.digest(data),
                    size=len(data),
                    seconds=perf_counter() - started,
                    tokens=len(req.ids),
                )
            )
            if handle.write(data) != len(data):
                raise IOError("Short write")

    notes = []
    h = c.install(raw, run)
    record = dict(first=first, source=pin, code=code, ink=s.INK, items=notes, sha=h)
    return record, c.save(meta, record), False


class Examples:
    def __init__(self, rows, closed):
        self.rows = rows
        self.closed = closed
        self.files = closed["files"]

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        for first in range(0, len(self), PART):
            key = name(first)
            stamp = c.read(s.W / (key + ".json"), self.files[key + ".json"])
            if (
                stamp["first"] != first
                or stamp["source"] != self.closed["source"]
                or stamp["ink"] != s.INK
                or stamp["sha"] != self.files[key + ".bin"]
            ):
                raise ValueError("Different training block")
            with c.check(s.W / (key + ".bin"), stamp["sha"]).open("rb") as stream:
                for row, desc in zip(
                    self.rows[first : first + PART], stamp["items"], strict=True
                ):
                    data = stream.read(desc["size"])
                    h, w = row["grid"]
                    if c.digest(data) != desc["observation"] or desc[
                        "request"
                    ] != describe(row):
                        raise ValueError("Different training signal")
                    x = np.frombuffer(data, "<f2").reshape(2, h * w, r.HEADS)
                    yield x, occupancy(row["size"], (h, w), row["box"])
                if stream.read(1):
                    raise ValueError("Unused training bytes")


def main(pin):
    begin = s.start("record", True)
    cohort = source.roster(pin)
    f.sealed(cohort["edition"], [source.ZIP])
    train = source.data("train", cohort)
    bound = s.bind(
        "record",
        s.path("source"),
        old.R / "writer.py",
        *old.NET,
        inkstudy.path("fit-ink"),
        inkstudy.R / "study.py",
    )
    code = c.digest(c.orjson.dumps(bound, option=c.orjson.OPT_SORT_KEYS))
    gpu, files = {}, {}
    elapsed = 0.0
    reused = []
    with writer.opened(gpu, s.INK) as reader, ZipFile(source.IMAGES) as z:
        for i in range(0, len(train), PART):
            items = train[i : i + PART]
            obj, sha, earlier = part(reader, z, items, i, pin, code)
            if earlier:
                reused.append(i)
            elapsed += sum(v["seconds"] for v in obj["items"])
            files[name(i) + ".bin"] = obj["sha"]
            files[name(i) + ".json"] = sha
            print("seen", i + len(items), len(train), round(elapsed, 2), flush=True)
    s.release(
        "record",
        begin,
        bound,
        ink=s.INK,
        source=pin,
        files=files,
        rows=len(train),
        gpu=gpu,
        acquisition_s=elapsed,
        sites=cohort["training"]["kept"]["sites"],
        recovered=reused,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
