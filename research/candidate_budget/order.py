"""Select both page lists without opening any archived replies or targets."""

from decimal import Decimal, localcontext
import sys

from equisymbol.document_eye import library, pages, bounded_evidence as rule, evidence
from research.reading_evidence import study as u, votes, source
from research.reading_library import editions
from . import study as s
from .study import c, p, d

STAGE = "order"
LEDGER = "order.gz"
FILES = (
    s.R / "order.py",
    s.S / "bounded_evidence.py",
    s.A / "kernel.json",
    "research/formal/BoundedEvidence.lean",
    "research/reading_library/editions.py",
    u.R / "study.py",
    *votes.FILES,
    *(u.path(k) for k in ("check", "result", "seal", "write", "votes")),
)


def audit():
    release = u.read("check", s.BASELINE)
    report = u.read("result", release["result"])
    original = u.read("seal", report["seal"])
    out = u.read("write", original["write"])
    scores = u.read("votes", out["votes"])
    return scores, original, out, report


def packets(scores):
    return source.intake(scores["book"], scores["document"])


def decide(rows, kind):
    calls = [r["by"][kind] for r in rows]
    values = [x["logits"] for x in calls]
    n = len(calls)
    assert 1 <= n <= 5
    origin = evidence.best(values)
    for k in range(1, n + 1):
        pick, end = rule.decision(values[:k], n)
        if end:
            break
    assert end and rule.decision(values, n) == (pick, True)
    with localcontext() as context:
        context.prec = 48
        costs = []
        for i, x in enumerate(calls, 1):
            (a, b), (y, z) = x["logits"]
            h = (Decimal(a) + Decimal(z) - Decimal(b) - Decimal(y)) / 2
            assert Decimal(x["margin"]) == h
            costs.append(i * (1 + 15 * (-h).exp()))
        exact = costs.index(min(costs))
        first = next(j for j in range(1, n + 1) if j == n or min(costs[:j]) <= j + 1)
        assert pick == exact and k == first and pick <= origin
    elapsed = [v["seconds"] for v in calls]
    assert min(elapsed) > 0
    return dict(
        rank=pick + 1,
        page=rows[pick]["page"],
        rgb=rows[pick]["rgb"],
        rank_before=origin + 1,
        visits=k,
        available=n,
        elapsed=sum(elapsed[:k]),
        full=sum(elapsed),
    )


def scans(packs, scores):
    cases, _, _, records, _ = packs
    memo = []
    unique = 0
    # Render at the original scale directly from the named PDFs and check every slot.
    for family, names in (("books", p.ALL), ("reports", records)):
        for g, name in enumerate(names):
            batch = [q for q in cases if q["kind"] == family and q["group"] == g]
            assert batch
            file = editions.book(name) if family == "books" else d.document(name)
            with library.pdf(library.source(file)) as doc:
                seen = {}
                for entry in batch:
                    i = entry["i"]
                    packet = votes.pack(scores, cases, i)
                    assert len(packet["rows"]) == min(len(doc), 5)
                    for r in packet["rows"]:
                        j = r["page"]
                        assert 1 <= j <= len(doc)
                        if j not in seen:
                            seen[j] = pages.identity(library.render(doc, j - 1))
                        assert seen[j] == r["rgb"]
                    normal = decide(packet["rows"], "normal")
                    shifted = decide(packet["rows"], "rotated")
                    first, full, other = (
                        packet["choice"][k] for k in ("first", "read", "rotated")
                    )
                    assert full == entry["top"][normal["rank_before"] - 1]
                    assert other == entry["top"][shifted["rank_before"] - 1]
                    wanted = dict(
                        first=first,
                        read=full,
                        bounded=normal["page"],
                        displaced=shifted["page"],
                    )
                    memo.append(
                        dict(
                            i=i,
                            kind=family,
                            group=g,
                            ink=entry["ink"],
                            normal=normal,
                            rotated=shifted,
                            choice=wanted,
                            images={k: seen[j] for k, j in wanted.items()},
                        )
                    )
                unique += len(seen)
    memo.sort(key=lambda h: h["i"])
    assert [r["i"] for r in memo] == list(range(184))
    return memo, unique


def tally(rows, key):
    data = [r[key] for r in rows]
    visits = sum(r["visits"] for r in data)
    total = sum(r["available"] for r in data)
    return dict(
        requests=len(data),
        visits=visits,
        before=total,
        saving=1 - visits / total,
        changed=sum(r["rank"] != r["rank_before"] for r in data),
        distribution=[sum(r["visits"] == j for r in data) for j in range(1, 6)],
        spent=votes.timing([r["elapsed"] for r in data]),
        previously=votes.timing([r["full"] for r in data]),
    )


def main(pin):
    assert pin == s.BASELINE
    t, b = s.begin(STAGE, *FILES)
    scores, original, out, report = audit()
    pairs, unique = scans(packets(scores), scores)
    summary = {
        k: {a: tally([r for r in pairs if r["kind"] == k], a) for a in votes.VIEWS}
        for k in ("books", "reports")
    }
    s.publish(
        STAGE,
        t,
        b,
        baseline=pin,
        old_seal=report["seal"],
        old_write=original["write"],
        old_votes=out["votes"],
        files={LEDGER: c.rows(s.W / LEDGER, pairs)},
        original_pictures=unique,
        summary=summary,
        disagreements=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
