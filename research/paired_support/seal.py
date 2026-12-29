"""Recover raw source rectangles and adjudication gates before looking at any label."""

from io import BytesIO
from collections import Counter
from zipfile import ZipFile
import sys
import math
from PIL import Image
import numpy as np

from research.quote_or_silence import seal as original
from research.visual_evidence import grade as geometry
from radial.stream_folio import Glyph, Folio
from . import study as s, write as w
from .study import c

POLICIES = (
    "always",
    "decline",
    "confidence",
    "separated",
    "confidence_cal",
    "separated_cal",
    "single",
    "paired",
)
ACTIONS = "decisions.jsonl.gz"


def files():
    return [
        s.R / "seal.py",
        s.path("write"),
        *w.files(),
        "research/grade_stream_glance.py",
        "research/visual_reading/replay.py",
        "research/visual_evidence/grade.py",
    ]


def archive(book):
    for name, doc in book["packages"].items():
        p, z = w.orig.material(name)
        c.check(p, doc["answers"])
        c.check(z, doc["archive"])
    return book["packages"]


def older(label, packs):
    for row in original.rows("reader" if label == "time" else "compact", packs):
        if row["kind"] != "retention":
            yield row


def decision(logits, cuts):
    assert len(logits) == 5 and all(map(math.isfinite, logits))
    i = int(np.argmax(logits[3:]))
    diff = logits[0] - logits[2]
    cut = cuts[i]["threshold"]
    return dict(language=i, value=diff, cutoff=cut, accepted=diff >= cut)


def commands(row, prior, cuts):
    if row["failure"]:
        return None
    section = row["decision"]
    lang = int(section["paired"]["language"])
    flags = dict(always=True, decline=False)
    for k in ("confidence", "separated"):
        flags[k] = prior["decisions"][k]
        flags[k + "_cal"] = prior["scores"][k] >= cuts[k][lang]["threshold"]
    for k in s.ARMS:
        flags[k] = section[k]["accepted"]
    assert list(sorted(flags)) == sorted(POLICIES)
    return dict(flags=flags, id=row["id"], view=row["view"], lang=lang)


def calibration(doc):
    with np.load(
        s.file(doc, w.fit.CHECK), allow_pickle=False
    ) as z, w.fit.extract.earlier() as x:
        for k, groups in doc["cuts"].items():
            v = (
                x[k]
                if k not in s.ARMS
                else z[k][:, 0].astype("d") - z[k][:, 2].astype("d")
            )
            for j, record in enumerate(groups):
                at = x["languages"] == j
                y = x["truth"][at]
                scores = v[at]
                h, p, n = (y == 0).sum(), (y < 2).sum(), (y == 2).sum()

                def merit(cut):
                    a = ((y == 0) & (scores >= cut)).sum()
                    b = ((y == 2) & (scores < cut)).sum()
                    return int(a * n + b * p), int(a), float(cut), int(b)

                optimum = max(t for t in map(merit, set(scores)) if 20 * t[1] >= 13 * h)
                assert record == dict(
                    threshold=optimum[2],
                    hits=optimum[1],
                    declines=optimum[3],
                    available=h,
                    positive=p,
                    absent=n,
                    utility=optimum[0] / (2 * p * n),
                )


def verify(label, output, head, packs, links, actions):
    name, archive_name = w.names(label)
    seen = set()
    stats = Counter()
    im_ref = None
    photo = None
    keys = ["paired"] if label == "time" else sorted(s.ARMS)
    stream = zip(
        w.requests(label), s.rows(output, name), older(label, packs), strict=True
    )
    with ZipFile(s.file(output, archive_name)) as z:

        def decode(key):
            raw = z.read(key)
            assert c.digest(raw) == key
            seen.add(key)
            return geometry.picture(raw)

        for (src, raw, _), r, prior in stream:
            assert all(prior[k] == r[k] == v for k, v in src.items())
            assert 0 < r["elapsed"] < 600 and math.isfinite(r["elapsed"])
            assert all(
                r.get(k) == prior.get(k)
                for k in (
                    "left",
                    "right",
                    "failure",
                    "detected",
                    "boxes",
                    "holes",
                    "spelling",
                    "original",
                    "working",
                )
            )
            index = (src["id"], src["view"])
            stats["n"] += 1
            if label == "full":
                assert index not in links
                links[index] = r.get("decision", {}).get("paired")
                actions.append(
                    dict(
                        id=src["id"],
                        view=src["view"],
                        decision=commands(r, prior, head["cuts"]),
                    )
                )
            else:
                a, b = links[index], r.get("decision", {}).get("paired")
                if a is None or b is None:
                    assert a is b
                else:
                    assert set(a) == set(b)
                    assert all(a[k] == b[k] for k in a if k != "value")
                    drift = abs(a["value"] - b["value"])
                    assert drift <= 4e-6
                    stats["unequal_support"] += int(drift != 0)
                    stats["max_support_error"] = max(stats["max_support_error"], drift)
            if r["failure"]:
                assert original.removed(r)
                stats["failed"] += 1
                continue
            # Probability can round differently under repeated scatter addition.
            # Always use the original recorded score and decision for both controls.
            drift = abs(r["confidence"] - prior["scores"]["confidence"])
            assert drift <= 4e-6, drift
            stats["unequal_confidence"] += int(drift != 0)
            stats["max_confidence_error"] = max(stats["max_confidence_error"], drift)
            lang = r["decision"]["paired"]["language"]
            cut = head["cuts"]["confidence"][lang]["threshold"]
            assert (r["confidence"] >= cut) == (prior["scores"]["confidence"] >= cut)
            assert sorted(r["logits"]) == sorted(r["decision"]) == keys
            for k in keys:
                d = decision(r["logits"][k], head["cuts"][k])
                assert r["decision"][k] == d
                stats["released_" + k] += int(d["accepted"])
                stats["language_" + k] += int(
                    ("en", "zh")[d["language"]] == r["language"]
                )
            if im_ref != src["image"]:
                with Image.open(BytesIO(raw)) as image:
                    photo = image.convert("RGBA")
                im_ref = src["image"]
            items = Folio(tuple(Glyph.from_image(photo.crop(b)) for b in r["boxes"]))
            assert len(items) == r["right"] - r["left"] and 1 <= len(items) <= 96
            assert decode(r["original"]) == items
            estimated = geometry.decoder(decode(r["working"]).cells)
            assert r["spelling"] == estimated.text and r["holes"] == list(
                estimated.holes
            )
            stats["marks"] += len(items)
        assert len(z.namelist()) == len(seen) and seen == set(z.namelist())
    assert stats["n"] == w.RUNS[label]
    return dict(stats)


def main(pin):
    t, b = s.begin("seal", *files())
    output = s.read("write", pin)
    head = s.read("fit", output["fit"])
    calibration(head)
    packs = archive(s.previous()[0])
    board = packs["general"]["cost"]
    tag = board["before"]["boards"][0]["uuid"]
    assert tag == board["after"]["boards"][0]["uuid"]
    assert all(
        rec and rec["boards"][0]["uuid"] == tag for rec in output["board"]["boundary"]
    )
    groups = {}
    links = {}
    actions = []
    for label in w.RUNS:
        groups[label] = verify(label, output, head, packs, links, actions)
        print(label, groups[label], flush=True)
    s.end(
        "seal",
        t,
        b,
        write=pin,
        counts=groups,
        native=output["files"],
        files={ACTIONS: c.rows(s.W / ACTIONS, actions)},
        same_board=tag,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
