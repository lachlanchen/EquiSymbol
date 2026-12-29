"""Reconstruct the registered readings and every emitted crop without a target."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import print_run
from equisymbol.visible_reply import Carrier
from equisymbol.document_eye import answer, retina, overlap, runtime
from research.document_eye import raw, evidence
from . import study as h, write as w
from .study import c, z, previous


def observations(marks, kinds):
    if not len(marks):
        return
    assert marks.shape[1] == 22 and np.isfinite(marks).all()
    a = marks[:, :5]
    assert np.all((a == a.astype(int)) & (a >= 0) & (a < kinds))
    assert (np.diff(np.sort(a), axis=-1) > 0).all()
    assert np.min(marks[:, 5:10]) >= 0
    assert np.allclose(marks[:, 5:10].sum(-1), 1, rtol=2e-6, atol=1e-6)


def revised(data, scores):
    assert scores.shape == (len(data), 5) and np.isfinite(scores).all()
    # Compute the product in unnormalized probability space after a row shift.
    # Compare to the deployed log-space calculation after the float32 round trip.
    w = np.asarray(scores, dtype=float)
    local = np.maximum(1e-12, data[:, 5:10].astype(float))
    logits = local * np.exp(w - w.max(axis=-1, keepdims=True))
    post = (logits / logits.sum(axis=-1, keepdims=True)).astype(np.float32)
    ids = data[np.arange(len(data)), post.argmax(-1)].astype(np.int32)
    return post, ids


def positions(output):
    if not len(output):
        return []
    assert output.shape[1] == 15 and np.isfinite(output).all()
    scores = output.astype("d")
    sizes = overlap.grid(len(scores))
    field = scores[:, 0:1] * scores[:, 1:]
    order = overlap.phi(sizes) @ field.T
    # Partition each row at the requested count instead of sorting every site.
    totals = []
    for j, amount in enumerate(sizes):
        top = -np.partition(-order[j], amount - 1)[:amount]
        totals.append(np.sort(top)[::-1].sum())
    rank = int(np.argmax(totals))
    locations = np.lexsort((np.arange(len(scores)), -order[rank]))[: sizes[rank]]
    return np.sort(locations).tolist()


def checked_page(src, rawdata, doc, u, actual, counts):
    assert u["sha"] == doc["source"] and u["ink"] == doc["question"]
    assert doc["index"] == u["index"] and doc["arrays"] == actual
    mark = rawdata["mark"]
    observations(mark, len(src))
    spatial = rawdata["coords"]
    assert spatial.shape == (len(mark), 4)
    assert np.array_equal(retina.frames(spatial, tuple(u["size"])), rawdata["frames"])
    assert doc["pre_limit"] >= len(spatial)
    assert rawdata["ask"].shape == (len(u["binary"]) // 128, 22)
    assert np.isfinite(rawdata["ask"]).all()
    assert np.allclose(rawdata["ask"][:, 5:10].sum(-1), 1)
    for signal in ("scores", "displaced"):
        p, ids = revised(mark, rawdata[signal])
        val = "context" if signal == "scores" else "rotated"
        rawdata[val] = ids
        if val == "context":
            new = rawdata["corrected"]
            assert np.array_equal(mark[:, :5], new[:, :5]) and np.array_equal(
                mark[:, 10:], new[:, 10:]
            )
            assert np.allclose(new[:, 5:10], p, atol=1e-7, rtol=1e-6)
            assert np.array_equal(new[:, 5:10].argmax(-1), p.argmax(-1))
    counts.update(photos=1, sites=len(mark), entries=5 * len(mark))
    return rawdata


def replay_delivery(
    i, key, source, archive, attrs, data, site_values, labels, counts, seen
):
    f = attrs["frames"]
    choices = attrs["sites"]
    assert positions(site_values[key + "_field"]) == choices
    assert len(site_values[key + "_field"]) == len(data["frames"])
    assert choices == sorted(set(choices)) and f == data["frames"][choices].tolist()
    isolated = site_values[key + "_isolated"]
    assert len(isolated) == len(choices)
    observations(isolated, len(labels))
    assert attrs["isolated"] == "".join(labels[int(j)] for j in isolated[:, 0])
    tape = answer.Tape(data["frames"].astype("<i4"), data["rgb"])
    assert attrs["identity"] == tape.fingerprint(choices)
    assert attrs["stop"] == (
        "complete" if choices else ("empty" if len(tape) else "no_marks")
    )
    if not choices:
        assert not attrs["body"] and not attrs["locations"]
        return
    for k in ("eqg", "png"):
        name = f"{i}/{key}.{k}"
        assert name not in seen and c.digest(archive.read(name)) == attrs["body"][name]
        seen.add(name)
    expect = Folio(tuple(Glyph.from_image(source.crop(tuple(r))) for r in f))
    glyphs = Carrier.receive(lexicon(), archive.read(f"{i}/{key}.eqg"))
    assert not glyphs.corrections and glyphs.ink == expect
    with Image.open(BytesIO(archive.read(f"{i}/{key}.png"))) as image:
        assert print_run.recover(image, attrs["locations"]) == expect
    counts.update(
        replies=1, cells=len(f), pixels=sum((a - x) * (b - y) for x, y, a, b in f)
    )


def audit(write, source, units, labels):
    ledger = list(h.rows(write, w.LEDGER))
    counts = Counter()
    members = set()
    assert len(ledger) == len(units) == write["n"]
    with ZipFile(h.file(write, w.CROPS)) as archive, ZipFile(
        h.file(source, h.PHOTOS)
    ) as inp:

        def read(i):
            arrays, sha = evidence.load(archive, i)
            members.add(str(i))
            checked = checked_page(labels, arrays, ledger[i], units[i], sha, counts)
            picture = raw.decode(previous.pixel(inp, units[i]))
            assert list(picture.size) == units[i]["size"]
            raw0 = np.asarray(picture)
            checked["rgb"] = np.frombuffer(
                b"".join(raw0[y:b, x:a].tobytes() for x, y, a, b in checked["frames"]),
                np.uint8,
            )
            return picture, checked

        initial = current = read(0)
        for i, row in enumerate(ledger):
            k = (i + 1) % len(units)
            donor = read(k) if k else initial
            assert set(row["delivered"]) == set(w.ACTIONS)
            answers = {}
            for key, value in row["delivered"].items():
                move = key == "exchange_p"
                assert value["page"] == (k if move else i) and value["query"] == (
                    k if key == "exchange_q" else i
                )
                image, d = donor if move else current
                replay_delivery(
                    i,
                    key,
                    image,
                    archive,
                    value,
                    d,
                    current[1],
                    labels,
                    counts,
                    members,
                )

                def spell(vec):
                    return "".join(labels[int(vec[j])] for j in value["sites"])

                if key == "original":
                    answers.update(
                        isolated=value["isolated"],
                        page=spell(d["mark"][:, 0]),
                        context=spell(d["context"]),
                        rotated=spell(d["rotated"]),
                    )
                elif key == "revisit":
                    answers.update(
                        reread=spell(d["context"]), revisited_isolated=value["isolated"]
                    )
                else:
                    answers["other_p" if move else "other_q"] = spell(d["context"])
                counts.update(paths=1)
            assert answers == row["readings"]
            counts.update(spellings=len(answers))
            current = donor
            if (i + 1) % 64 == 0:
                print(i + 1, "recounted", flush=True)
        assert len(members) == len(archive.namelist()) and members == set(
            archive.namelist()
        )
    return dict(counts)


def main(pin):
    ts, b = h.start(
        "seal",
        h.R / "seal.py",
        h.path("write"),
        z.R / "raw.py",
        z.S / "overlap.py",
        *w.contract(),
    )
    write = h.read("write", pin)
    src, units = h.sources(write["reservation"])
    spec = z.read("package", src["package"])
    cfg, _, _ = runtime.load_spec(z.W, spec["files"][runtime.NAME])
    checked = audit(write, src, units, cfg["labels"])
    assert checked["paths"] == 4 * len(units) and checked["spellings"] == 8 * len(units)
    h.publish(
        "seal",
        ts,
        b,
        write=pin,
        verified=True,
        files=write["files"],
        reservation=write["reservation"],
        checked=checked,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
