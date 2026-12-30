"""Check the entire input and output chain before allowing an annotation join."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.stream_camera import seal as original
from . import readers, study as s, emit as e
from .study import c


def line(check, example, page, q, bank):
    reply = example["reply"]
    if reply["stop"] == "unavailable":
        assert example["trace"] is None and reply["text"] is None
        answer = dict(stop="unavailable", message=reply["message"])
    else:
        answer = example["trace"]
        assert (
            reply["stop"] == answer["stop"] == "complete"
            and reply["text"] == answer["answer"]["text"]
        )
        assert (
            reply["raw"] == answer["original"]["sha"]
            and reply["reading"] == answer["answer"]["sha"]
        )
    check.one(dict(**answer, seconds=example["ns"] * 1e-9), page, q, "stream", 1, bank)


def generator(proc, example, page, q, info):
    reply = example["reply"]
    if reply["stop"] == "unavailable":
        assert not example["trace"] and not reply["text"]
        return
    restored = readers.manifest(readers.snapshot(proc, page, q))
    assert restored == example["trace"]
    out = readers.gen.decode(proc, reply["ids"], info["stops"])
    assert out == reply and info["instruction"] == readers.INSTRUCTION


def records(doc):
    return s.rows(doc, e.log(doc["stage"]))


def test(arm, pin, picture):
    from transformers import AutoProcessor

    assert arm in s.ARMS
    stage = "seal-" + arm
    t, b = s.begin(
        stage,
        s.R / "readers.py",
        s.R / "emit.py",
        s.R / "seal.py",
        s.OLD / "seal.py",
        c.check(s.path(arm), pin),
        c.check(s.path("render"), picture),
    )
    report = s.read(arm, pin)
    assert report["render"] == picture
    info, pixels = e.queries(picture)
    archive = None
    if arm == "lines":
        archive = ZipFile(s.file(report, e.CACHE))
        packets = original.Packets(archive)
        code = original.bank()
        assert report["model"]["reader"] == readers.vision.p.ROOT
    else:
        folder, rev = readers.location(arm)
        assert rev == report["model"]["checkpoint"]
        proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
    tally = Counter()
    seq = iter(records(report))
    summary = {}
    try:
        for part in ("warm", *e.TIMED):
            n = Counter()
            timing = 0
            for i, r in enumerate(info[part]):
                record = next(seq)
                assert (
                    record["ref"] == r and record["part"] == part and record["ns"] > 0
                )
                raw, query = pixels[r["page"]], pixels[r["question"]]
                timing += record["ns"]
                n[record["reply"]["stop"]] += 1
                if arm == "lines":
                    line(packets, record, raw, query, code)
                else:
                    generator(proc, record, raw, query, report["model"])
                if (i + 1) % 160 == 0:
                    print(part, i + 1, flush=True)
            z = report["sessions"][part]
            assert z["stops"] == n and z["calls"] == sum(n.values())
            assert abs(z["seconds"] - timing * 1e-9) < 1e-7
            summary[part] = n
        assert next(seq, None) is None
        if arm == "lines":
            assert len(packets.keys) == len(archive.infolist()) and packets.keys == set(
                archive.namelist()
            )
            tally = packets.n
    finally:
        if archive:
            archive.close()
    s.finish(
        stage,
        t,
        b,
        arm=arm,
        render=picture,
        emission=pin,
        tally=tally,
        counts=summary,
        verified=True,
    )


def join(*pins):
    assert len(pins) == len(s.ARMS)
    req = dict(zip(s.ARMS, pins, strict=True))
    t, b = s.begin(
        "closure",
        s.R / "seal.py",
        *[c.check(s.path("seal-" + k), p) for k, p in req.items()],
    )
    verify = {k: s.read("seal-" + k, p) for k, p in req.items()}
    assert all(r["verified"] and k == r["arm"] for k, r in verify.items())
    image = {r["render"] for r in verify.values()}
    assert len(image) == 1
    series = {k: v["emission"] for k, v in verify.items()}
    uuids = set()
    for arm, key in series.items():
        r = s.read(arm, key)
        for file in r["files"]:
            s.file(r, file)
        for part in r["sessions"].values():
            for event in part["board"]["boundary"]:
                assert len(event["boards"]) == 1
                uuids.add(event["boards"][0]["uuid"])
    assert len(uuids) == 1
    s.finish(
        "closure",
        t,
        b,
        render=image.pop(),
        uuid=uuids.pop(),
        seals=req,
        emissions=series,
        verified=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "closure":
        join(*sys.argv[2:])
    else:
        test(*sys.argv[1:])
