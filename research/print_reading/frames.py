"""Read each original print once. No answers or reference spellings enter the eye."""

from collections import Counter
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo

import cv2
from rapidfuzz.distance import Levenshtein
from radial import stream_image_input as o
from equisymbol.visual_dialogue import printed_question as q, reading
from . import selection as s
from .selection import c, E, C, W, ink

VIEWS = ("plain", "second")
DESCRIPTORS = "eye.jsonl.gz"
PHOTOS = "sheets.zip"


def assets():
    base = o.MODEL.relative_to(Path.cwd())
    spec = c.read(base / "vision.json", o.VISION)
    return {
        **{str(base / k): v for k, v in spec["sha256"].items() if k != "bytes.json"},
        str(base / "vision.json"): o.VISION,
        **{str(k): v for k, v in o.materials("print").items()},
    }


def deps():
    return c.pins(
        [
            C / "frames.py",
            C / "selection.py",
            Path("equisymbol/visual_dialogue/printed_question.py"),
            "equisymbol/visual_dialogue/reading.py",
            "radial/stream_image_input.py",
            "radial/stream_capture.py",
            "radial/glyph_prefix.py",
            "radial/glyph_steady.py",
            "radial/glyph_line.py",
            "radial/glyph_pixels.py",
            "radial/stream_vision.py",
        ]
    )


def photos(src, split):
    originals = nullcontext()
    if split == s.AGAIN:
        before, images = s.prior.restore(s.old.REPEATED)
        originals = ZipFile(images)
    with originals as z:
        for r in s.roster(src, split):
            if z is not None:
                a = before[r["ordinal"]]
                assert (r["id"], r["photo"], r["text"]) == (
                    a["id"],
                    a["png"],
                    a["text"],
                )
                photo = z.read(a["png"] + ".png")
                assert c.digest(photo) == a["png"]
                yield r, "original", photo
            else:
                for view in VIEWS:
                    alt = view == VIEWS[-1]
                    im = ink.snapshot(
                        r["text"], serif=alt, damage=r["damage"] if alt else 0
                    )
                    d = BytesIO()
                    im.save(d, "PNG")
                    yield r, view, d.getvalue()


def compare(a, b):
    """Keep line breaks in the model. Only this diagnostic can ignore spaces."""

    def counts(src, guess):
        return dict(
            n=len(src), errors=Levenshtein.distance(src, guess), exact=int(src == guess)
        )

    return dict(
        raw=counts(a, b),
        ink=counts("".join(a.split()), "".join(b.split())),
        digits=counts(
            "".join(x for x in a if x.isdigit()), "".join(x for x in b if x.isdigit())
        ),
    )


def opening(split):
    return s.FIT if split == s.FIT else "held"


def sets(stage):
    if stage == s.FIT:
        return (stage,)
    if stage == "held":
        return (s.TEST, s.AGAIN)
    raise ValueError(stage)


def collect(stage, pin):
    tick = c.start()
    cv2.setNumThreads(1)
    tests = sets(stage)
    dest = E / ("camera-" + stage + ".json")
    folder = W / "camera" / stage
    if folder.exists() or dest.exists():
        raise FileExistsError(folder)
    bindings = {**assets(), **deps(), str(E / "selection.json"): pin}
    c.verify(bindings)
    start = monotonic()
    eye = q.Eye()
    omitted = False
    loaded = monotonic() - start
    with TemporaryDirectory(dir=W) as tmp:
        root = Path(tmp) / stage
        root.mkdir()
        observations = []
        saved = set()
        group = {}
        hashes = set()
        with ZipFile(root / PHOTOS, "w") as out:

            def asset(raw, suffix):
                name = c.digest(raw)
                if name + suffix not in saved:
                    out.writestr(ZipInfo(name + suffix), raw)
                    saved.add(name + suffix)
                return name

            for split in tests:
                for info, view, b in photos(pin, split):
                    started = monotonic()
                    record = eye.read(b)
                    seconds = monotonic() - started
                    data = record.evidence()
                    g = record.marks
                    payload = asset(g.assets()["glyphs.eqg"], ".eqg") if g else None
                    if g is None:
                        omitted = True
                    name = asset(b, ".png")
                    if split in s.NEW:
                        if name in hashes:
                            raise ValueError("Unexpected duplicate between new stimuli")
                        hashes.add(name)
                    row = dict(
                        split=split,
                        id=info["id"],
                        view=view,
                        group=info["group"],
                        i=info["i"],
                        limit=info["limit"],
                        frame=name,
                        marks=payload,
                        eye=data,
                        time=seconds,
                    )
                    observations.append(row)
                    measured = compare(info["text"], g.spelling() if g else "")
                    sums = group.setdefault(
                        split + "/" + info["group"] + "/" + view, Counter()
                    )
                    sums.update(
                        dict(
                            images=1,
                            wall_s=seconds,
                            crops=sum(
                                cell.box is not None
                                for cell in record.capture.folio.cells
                            ),
                            no_spelling=int(not g),
                            **{
                                k + "_" + m: n
                                for k, v in measured.items()
                                for m, n in v.items()
                            },
                        )
                    )
                    if len(observations) % 128 == 0:
                        print(
                            "camera",
                            len(observations),
                            round(c.cost(tick)["wall_s"], 2),
                            flush=True,
                        )
        files = {
            DESCRIPTORS: c.rows(root / DESCRIPTORS, observations),
            PHOTOS: c.sha(root / PHOTOS),
        }
        # Check exact anonymous pixels on reload. Empty readings stay empty.
        with ZipFile(root / PHOTOS) as archive:
            assert len(archive.namelist()) == len(saved)
            assert set(archive.namelist()) == saved
            for row in observations:
                recover(archive, row)
        if stage == "held":
            old = c.read(E / "camera-fit.json")
            assert old["inputs"] == pin
            bindings[str(E / "camera-fit.json")] = c.sha(E / "camera-fit.json")
            originals = {
                x["frame"]
                for x in c.consume(
                    W / "camera" / s.FIT / DESCRIPTORS, old["files"][DESCRIPTORS]
                )
            }
            if originals.intersection(x["frame"] for x in observations):
                raise ValueError("Teaching and held photograph overlap")
        c.verify(bindings)
        folder.parent.mkdir(parents=True, exist_ok=True)
        root.rename(folder)
    output = dict(
        inputs=pin,
        bindings=bindings,
        stage=stage,
        files=files,
        splits=tests,
        observations=len(observations),
        groups=group,
        load=loaded,
        missing_any=omitted,
        parameters=sum(p.numel() for p in eye.model.parameters()),
        storage_bytes=sum(Path(name).stat().st_size for name in assets()),
        elapsed=c.cost(tick),
    )
    print(
        "camera",
        stage,
        c.save(dest, output),
        len(observations),
        output["elapsed"]["wall_s"],
    )


def recover(z, info):
    raw = z.read(info["frame"] + ".png")
    assert c.digest(raw) == info["frame"]
    guess = None
    if info["marks"]:
        value = z.read(info["marks"] + ".eqg")
        assert c.digest(value) == info["marks"]
        guess = reading.channel(reading.opaque(value))
        assert guess.spelling()
    assert (guess.glyphs.fingerprint if guess else None) == info["eye"]["proposed"]
    return raw, guess


def verified(stage, pin):
    record = c.read(E / ("camera-" + stage + ".json"), pin)
    c.verify(record["bindings"])
    folder = W / "camera" / stage
    assert record["stage"] == stage and set(record["files"]) == {DESCRIPTORS, PHOTOS}
    data = list(c.consume(folder / DESCRIPTORS, record["files"][DESCRIPTORS]))
    assert len(data) == record["observations"]
    return data, c.check(folder / PHOTOS, record["files"][PHOTOS])


if __name__ == "__main__":
    collect(*sys.argv[1:])
