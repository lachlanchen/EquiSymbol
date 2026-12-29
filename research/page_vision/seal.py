"""Bind every observed address to the source image and actual model selection."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.document_eye import retina, runtime
from research.document_eye import raw, evidence
from research.reading_neighbors import seal as replay
from . import study as h, write as w
from .study import z, prior, previous


def checkmarks(data, n, unit, doc, count):
    assert (
        doc["index"] == unit["index"]
        and doc["source"] == unit["sha"]
        and unit["ink"] == doc["question"]
    )
    marks = data["mark"]
    coords = data["coords"]
    assert len(marks) <= doc["pre_limit"] and coords.shape == (len(marks), 4)
    assert np.array_equal(retina.frames(coords, tuple(unit["size"])), data["frames"])
    assert data["ask"].shape == (len(unit["binary"]) // 128, 22)
    assert np.isfinite(data["ask"]).all() and np.allclose(
        data["ask"][:, 5:10].sum(1), 1
    )
    for name in w.CAMERAS:
        d = data[name]
        assert d.shape == marks.shape and np.array_equal(d[:, 10:], marks[:, 10:])
        replay.observations(d, n)
        if name in h.ARMS:
            assert (np.diff(d[:, 5:10], axis=1) <= 0).all()
    probabilities, labels = replay.revised(marks, data["scores"])
    assert np.array_equal(data["near"][:, :5], marks[:, :5])
    assert np.allclose(data["near"][:, 5:10], probabilities, rtol=1e-6, atol=1e-7)
    assert np.array_equal(labels, w.neighbors.winners(data["near"]))
    count.update(photos=1, sites=len(marks), questions=len(data["ask"]))


def audit(rec, panel, units, source, labels):
    rows = list(h.rows(rec, w.ledger(panel)))
    assert len(rows) == rec["panels"][panel]["n"] == len(units) > 1
    count = Counter()
    members = set()
    with ZipFile(source) as photos, ZipFile(h.file(rec, w.photos(panel))) as archive:

        def load(i):
            item = units[i]
            data, digest = evidence.load(archive, i)
            assert rows[i]["arrays"] == digest
            members.add(str(i))
            checkmarks(data, len(labels), item, rows[i], count)
            photo = raw.decode(previous.pixel(photos, item))
            assert list(photo.size) == item["size"]
            image = np.asarray(photo)
            data["rgb"] = np.frombuffer(
                b"".join(image[y:b, x:a].tobytes() for x, y, a, b in data["frames"]),
                np.uint8,
            )
            return photo, data

        current = first = load(0)
        for i, row in enumerate(rows):
            j = (i + 1) % len(units)
            donor = load(j) if j else first
            assert set(row["delivered"]) == set(w.ACTIONS) and set(
                row["readings"]
            ) == set(w.MODES)
            for act, answer in row["delivered"].items():
                edit = act == "exchange_p"
                assert answer["page"] == (j if edit else i)
                assert answer["query"] == (j if act == "exchange_q" else i)
                img, meta = donor if edit else current
                replay.replay_delivery(
                    i,
                    act,
                    img,
                    archive,
                    answer,
                    meta,
                    current[1],
                    labels,
                    count,
                    members,
                )
                count["actions"] += 1
            for name, (act, kind) in w.MODES.items():
                answer = row["delivered"][act]
                data = (donor if act == "exchange_p" else current)[1]
                if kind:
                    indices = answer["sites"]
                    d = data[kind][indices]
                    text = "".join(
                        labels[int(a[b])]
                        for a, b in zip(
                            d, d[:, 5:10].astype(float).argmax(1), strict=True
                        )
                    )
                else:
                    text = answer["isolated"]
                assert row["readings"][name] == text
                count["readings"] += 1
            current = donor
        assert len(members) == len(archive.namelist()) and members == set(
            archive.namelist()
        )
    assert count["actions"] == len(units) * len(w.ACTIONS)
    assert count["readings"] == len(units) * len(w.MODES)
    return dict(count)


def main(pin):
    t, b = h.start(
        "seal",
        h.R / "seal.py",
        h.path("write"),
        z.S / "overlap.py",
        prior.R / "seal.py",
        *w.contract(),
    )
    release = h.record("write", pin)
    assert release["modes"] == {k: list(v) for k, v in w.MODES.items()}
    assert len(release["files"]) == 2 * len(h.SETS)
    reservation, groups = h.units(release["reservation"])
    info = z.read("package", reservation["package"])
    cfg, _, _ = runtime.load_spec(z.W, info["files"][runtime.NAME])
    checks = {}
    for name, (units, photos) in groups.items():
        checks[name] = audit(release, name, units, photos, cfg["labels"])
        print(name, checks[name], flush=True)
    h.finish(
        "seal",
        t,
        b,
        write=pin,
        reservation=release["reservation"],
        files=release["files"],
        panels=checks,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
