"""Retrospective display decisions on authenticated, unmodified chains."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("evidence/stream-v1/crossed-lessons")
DATA = Path(".local/stream-v1/crossed-lessons/outcomes.gz")
CHECK = "72cca4333bee4902f15cdc589fce8a821763a82b6b31c69b1267a443e232a44d"
PLAN = "948c7151a008966e768d48536f405ebf180bda371e268cb962ee9d697556c06f"
ARMS = ("incoming", "ordinary", "crossed")
CATEGORIES = ("neither", "only_final", "only_first", "complete")


def display(first, via, direct):
    return bool(first and via and via == direct)


def count(records, control):
    counts = Counter()
    for row in records:
        p = row["packets"]
        seen = bool(p["first"] and p["via"])
        if control:
            seen = display(p["first"], p["via"], p["direct"])
        if seen:
            v = row["score"]
            counts[CATEGORIES[2 * v["first"] + v["via"]]] += 1
    n = sum(counts.values())
    return dict(
        shown=n,
        withheld=len(records) - n,
        precision=counts["complete"] / n if n else None,
        **{k: counts[k] for k in CATEGORIES},
    )


def audit(rows, table):
    out = {}
    union = set()
    for arm in ARMS:
        records = [r["fields"][arm] for r in rows]
        scores = [r["score"] for r in records]
        for key in ("first", "via", "direct", "both", "bypassed"):
            assert sum(a[key] for a in scores) == table[arm][key]
        sid = {r["id"] for r in rows}
        assert len(sid) == len(rows)

        def success(key):
            return {r["id"] for r in rows if r["fields"][arm]["score"][key]}

        first, last = success("first"), success("via")
        assert first & last == success("both")
        union.update(first & last)
        answered = success("first_accept") & success("second_accept")
        agree = {
            r["id"]
            for r in rows
            if len({r["fields"][arm]["packets"][k] for k in ("direct", "via")}) == 1
        } & answered

        def verify(ids, control):
            result = count(records, control)
            assert result["shown"] == len(ids)
            assert result["complete"] == len(ids & first & last)
            assert result["only_first"] == len((ids & first) - last)
            assert result["only_final"] == len((ids & last) - first)
            assert result["neither"] == len(ids - first - last)
            assert result["withheld"] == len(sid - ids)
            return result

        full = verify(answered, False)
        subset = verify(agree, True)
        kept = subset["complete"]
        qualifies = (
            2 * kept >= len(first & last)
            and 5 * kept >= 4 * len(agree)
            and kept * len(answered) > len(agree) * full["complete"]
        )
        out[arm] = dict(
            original=full,
            agreement=subset,
            lost_correct=len(first & last) - kept,
            qualifies=qualifies,
        )
    assert len(union) == sum(
        any(r["fields"][a]["score"]["both"] for a in ARMS) for r in rows
    )
    return dict(total=len(rows), union=len(union), models=out), union


def main():
    def load(path, pin):
        value = path.read_bytes()
        assert sha256(value).hexdigest() == pin
        return value

    load(ROOT / "agreement.md", PLAN)
    verified = json.loads(load(ROOT / "check.json", CHECK))
    assert verified["verified"] and verified["requests"] == 10980
    result = json.loads(load(ROOT / "result.json", verified["result"]))
    ledger = result["files"][DATA.name]
    rows = [json.loads(v) for v in gzip.decompress(load(DATA, ledger)).splitlines()]
    assert len(rows) * len(ARMS) * 5 == verified["requests"]
    reports = {}
    hits = {}
    wiki = {}
    for group, d in result["scores"].items():
        part = [x for x in rows if x["cohort"] + "_" + x["view"] == group]
        assert len(part) == d["n"]
        reports[group], hits[group] = audit(part, d["table"])
        if group.startswith("wiki_"):
            wiki[group] = part
    a, b = wiki["wiki_pictured"], wiki["wiki_typed"]
    assert [x["id"] for x in a] == [x["id"] for x in b]
    either = sum(
        any(r["fields"][arm]["score"]["both"] for r in pair for arm in ARMS)
        for pair in zip(a, b, strict=True)
    )
    assert either == len(hits["wiki_typed"] | hits["wiki_pictured"])
    permitted = all(
        d["models"]["ordinary"]["qualifies"]
        for k, d in reports.items()
        if k.endswith("_pictured")
    )
    print(
        json.dumps(
            dict(
                check=CHECK,
                plan=PLAN,
                script=sha256(Path(__file__).read_bytes()).hexdigest(),
                ledger=ledger,
                verified=True,
                qualifies=permitted,
                panels=reports,
                wiki_either=either,
            ),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
