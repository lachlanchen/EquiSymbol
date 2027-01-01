"""Reopen every physical stream before making a masked packet of first windows."""

from collections import Counter, deque
from zipfile import ZipFile
import sys
import hmac
import secrets
import orjson

from equisymbol.ink_translation.reading import Input
from research.ink_translation import verify as previous
from . import study as s, emit, reserve, certificate
from .study import c

BLIND = "anonymous.jsonl.gz"
KEY = "review-key.bin"
JOIN = "identities.jsonl.gz"
GENRES = ("speech", "social", "news", "literary")


def images(plan, rows):
    docs = list(s.rows(plan, reserve.INDEX))
    assert docs == plan["index"] and len(docs) == 87
    skip = 0
    observed = {}
    with ZipFile(s.file(plan, reserve.PHOTOS)) as z:
        for a, b in zip(s.rows(plan, reserve.ROWS), rows, strict=True):
            assert all(
                a[k] == b[k]
                for k in (
                    "group",
                    "section",
                    "ordinal",
                    "order",
                    "id",
                    "domain",
                    "photo",
                    "overlap",
                )
            )
            doc = docs[a["ordinal"]]
            assert a["order"] == doc["order"] and a["group"] == doc["group"]
            assert c.digest(z.read(a["photo"] + ".png")) == a["photo"]
            assert (
                c.digest(reserve.print_source.print_page(a["prompt"], "en"))
                == a["photo"]
            )
            assert observed.get(a["ordinal"], 0) == a["section"]
            observed[a["ordinal"]] = a["section"] + 1
            assert a["raw"].encode() == bytes(b["typed"]["marks"])
            skip += a["unknown"]
    assert [observed[i] for i in range(87)] == [d["sections"] for d in docs]
    assert skip == plan["counts"]["unidentified"]


def ledger(output, profile, keys):
    checks = Counter()
    observed = set()
    proposals = []
    with ZipFile(s.file(output, emit.PACKETS)) as images:
        for i, (key, p, trace) in enumerate(
            zip(
                keys,
                s.rows(output, emit.ANSWERS),
                s.rows(output, emit.TRACES),
                strict=True,
            )
        ):
            assert p["index"] == i == trace["index"] and p["runs"] == list(key)
            assert set(p["answers"]) == set(emit.MODES)
            for name, a in p["answers"].items():
                previous.check_answer(name, a, images, profile, observed, None)
                checks["outputs"] += 1
                checks["strips"] += int(bool(a["packet"]))
                checks["glyphs"] += len(a["actions"])
            proof = certificate.check(
                trace["steps"], p["answers"]["full"], p["answers"]["generate"]
            )
            assert proof == p["sensitivity"]
            checks["steps"] += proof["actions"]
            proposals.append(p)
        assert len(observed) == output["unique_packets"] == len(images.namelist())
    assert checks["steps"] == output["steps"]
    return proposals, checks


def guide(cases):
    available = {k: deque() for k in GENRES}
    for row in sorted(cases, key=lambda v: v["order"]):
        if row["section"] == 0:
            available[row["domain"]].append(row)
    assert sum(map(len, available.values())) == 87
    picked = []
    while len(picked) < 32 and any(available.values()):
        for bucket in available.values():
            if bucket:
                picked.append(bucket.popleft())
            if len(picked) == 32:
                break
    assert len(picked) == len(set(v["group"] for v in picked)) == 32
    return picked


def conceal(rows, locations, proposals, key):
    cards = {}
    joined = []
    coverage = Counter()
    for row in guide(rows):
        j = locations["document", row["id"], "picture"]
        coverage[row["domain"]] += 1
        for arm in ("full", "write"):
            a = (
                proposals[j]["answers"][arm]
                if j is not None
                else dict(text="", stop="unavailable")
            )
            text = a["text"].strip()
            tag = hmac.new(key, orjson.dumps([row["id"], text]), "sha256").hexdigest()[
                :20
            ]
            record = dict(id=tag, source=row["prompt"], reply=text)
            assert cards.setdefault(tag, record) == record
            joined.append(
                dict(
                    case=row["id"], group=row["group"], arm=arm, stop=a["stop"], id=tag
                )
            )
    return [cards[t] for t in sorted(cards)], joined, dict(coverage)


def main(pin):
    t, b = s.begin(
        "verification",
        s.R / "verify.py",
        *emit.BINDINGS,
        s.initial.R / "verify.py",
        s.initial.R / "reserve.py",
        s.initial.R / "locate.py",
        c.check(s.path("outputs"), pin),
    )
    output = s.read("outputs", pin)
    camera_doc = s.read("camera", output["camera"])
    reserve_doc = s.read("reservation", camera_doc["reservation"])
    profile = Input(s.inventory())
    cases = emit.verify_inputs(camera_doc, profile)
    images(reserve_doc, [v for (p, _), v in cases.items() if p == "document"])
    old, original = previous.bind_sources(
        s.prior("inputs"), [v for (p, _), v in cases.items() if p != "document"]
    )
    assert len(old) == 372 and original == 43
    keys, routes, _ = emit.plans(cases)
    assert routes == list(s.rows(output, emit.ADDRESS))
    proposals, checks = ledger(output, profile.ink, keys)
    index = {(r["panel"], r["id"], r["view"]): r["location"] for r in routes}
    assert len(index) == len(routes) == len(cases) * 2
    secret = secrets.token_bytes(32)
    cards, links, coverage = conceal(
        s.rows(reserve_doc, reserve.ROWS), index, proposals, secret
    )
    files = {
        KEY: c.install(s.W / KEY, lambda f: f.write(secret)),
        BLIND: c.rows(s.W / BLIND, cards),
        JOIN: c.rows(s.W / JOIN, links),
    }
    print("verified", checks, coverage, len(cards), flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        camera=output["camera"],
        reservation=camera_doc["reservation"],
        checks=checks,
        cards=len(cards),
        files=files,
        coverage=coverage,
        conditions=len(links),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
