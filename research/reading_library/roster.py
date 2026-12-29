"""Continue the original source scan using only identifiers and photographs."""

from base64 import b64encode
from collections import Counter
from zipfile import ZipFile, ZipInfo
from research.document_eye import raw, reserve, evidence as e
from . import study as b
from .study import c, z


def identity(d):
    yield ("file", d["image"])
    yield ("hash", d["sha"])
    yield ("question", reserve.normalize(d["question"]))
    yield ("picture", d["ink"])
    if d["url"]:
        yield ("url", d["url"])


def keep(dev, images, prior, needed=b.N):
    seen = set()
    picked = []
    excluded = Counter()
    for d in sorted(dev, key=lambda u: (u["rank"], u["i"])):
        if d["excluded"] and d["excluded"] != ["after_limit"]:
            excluded[d["excluded"][0]] += 1
            continue
        assert d["rank"] == c.digest("document-eye-v1/" + d["id"]) and d[
            "qid"
        ] == c.digest(d["id"])
        assert d["ink"] == c.digest(reserve.glyphs(d["question"]))
        if set(identity(d)) & seen:
            excluded["repeat"] += 1
            continue
        if len(picked) == needed + len(prior):
            excluded["reserve"] += 1
            continue
        data = images[d["image"]]
        assert c.digest(data) == d["sha"] and raw.viewable(d["size"])
        try:
            size = raw.decode(data, "L").size
        except (OSError, ValueError):
            excluded["decode"] += 1
            continue
        assert list(size) == d["size"]
        if len(picked) < len(prior):
            before = prior[len(picked)]
            assert all(
                d[k] == before[k]
                for k in ("qid", "row", "i", "rank", "ink", "sha", "size")
            )
        picked.append(d)
        seen.update(identity(d))
    assert len(picked) + sum(excluded.values()) == len(dev)
    return picked[len(prior) :], seen, dict(excluded)


def main():
    tick, bound = b.start(
        "roster",
        b.R / "roster.py",
        z.R / "reserve.py",
        z.R / "evidence.py",
        z.parent.R / "origin.py",
        reserve.origin.FONT,
    )
    prev = z.read("reservation", b.PRIOR)
    prior = e.units(prev)
    dev = list(z.lines(prev, "dev.gz"))
    train = list(z.lines(prev, "train.gz"))
    file = z.source(prev["archive"])
    images = {}
    wanted = {
        x["image"] for x in dev if not x["excluded"] or x["excluded"] == ["after_limit"]
    }
    for _, key, data in raw.blocks(file, ("dev",)):
        if key in wanted:
            assert key not in images or images[key] == data
            images[key] = data
    assert images.keys() == wanted
    sample, seen, reasons = keep(dev, images, prior)
    assert len(prior) == 256 and len(sample) == b.N
    checked = 0
    for x in train:
        if not x["allowed"]:
            continue
        checked += 1
        common = {
            ("file", x["image"]),
            ("hash", x["sha"]),
            ("question", reserve.normalize(x["question"])),
        }
        if x["url"]:
            common.add(("url", x["url"]))
        q = x["question"]
        if len(q) <= 96 and (raw_q := reserve.glyphs(q)):
            common.add(("picture", c.digest(raw_q)))
        assert not seen.intersection(common)
    assert checked == prev["allowed"]["n"]
    ordered = sorted(sample, key=lambda row: row["sha"])
    page = {d["sha"]: j for j, d in enumerate(ordered)}
    packets = []
    for i, d in enumerate(sample):
        assert d["excluded"] == ["after_limit"]
        binary = reserve.glyphs(d["question"])
        packets.append(
            dict(
                index=i,
                page=page[d["sha"]],
                q=b64encode(binary).decode("ascii"),
                **{k: d[k] for k in ("i", "row", "qid", "rank", "ink", "sha", "size")},
            )
        )

    def write(f):
        with ZipFile(f, "w") as archive:
            for d in ordered:
                archive.writestr(ZipInfo(d["sha"]), images[d["image"]])

    files = {
        b.PHOTOS: c.install(b.W / b.PHOTOS, write),
        b.QUESTIONS: c.rows(b.W / b.QUESTIONS, packets),
    }
    with ZipFile(c.check(b.W / b.PHOTOS, files[b.PHOTOS])) as archive:
        for j, d in enumerate(c.consume(b.W / b.QUESTIONS, files[b.QUESTIONS])):
            assert d == packets[j] and b.pixel(archive, d) == images[sample[j]["image"]]
    b.publish(
        "roster",
        tick,
        bound,
        prior=b.PRIOR,
        archive=prev["archive"],
        n=len(sample),
        files=files,
        excluded=reasons,
        earlier=len(prior),
        train_checked=checked,
        sha_order=True,
        total_bytes=sum(len(images[d["image"]]) for d in sample),
    )


if __name__ == "__main__":
    main()
