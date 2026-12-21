"""Independent paired recount from the preserved item grades and browser responses."""

from base64 import b64decode
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np

PUBLIC = Path("evidence/stream-v1/reading-intention")
PRIVATE = Path(".local/stream-v1/reading-intention")
BROWSER = "4ddd2853397cf75f616c4ec04e4957120157d33a117390afb01888eae97a02e3"
RESULT = "df4c7ff8dbea73afe77aa97d75ad244bb1f60aacb159d4a203b9a04527eefa59"


def read(path, expected):
    b = path.read_bytes()
    if sha256(b).hexdigest() != expected:
        raise ValueError(path)
    return b


def delta(values, truth):
    n = len(values)
    idx = np.random.Generator(np.random.PCG64(1200390)).choice(n, (10000, n))
    estimates = values.mean(1)[idx].mean(1)
    assert (int((values > 0).sum()), int((values < 0).sum())) == (
        truth["gains"],
        truth["losses"],
    )
    np.testing.assert_allclose(
        [values.mean(), *np.quantile(estimates, [0.025, 0.975])],
        [truth["delta"], *truth["ci"]],
        rtol=0,
        atol=1e-14,
    )


def main():
    result = json.loads(read(PUBLIC / "result.json", RESULT))
    rows = [
        json.loads(x)
        for x in gzip.decompress(
            read(PRIVATE / "checked.jsonl.gz", result["ledger"])
        ).splitlines()
    ]
    assert len({r["i"] for r in rows}) == len(rows) == 1024
    intervals = 0
    tables = 0
    for group, info in result["positive"].items():
        data = [x for x in rows if x["group"] == group]
        by = {(x["rank"], x["lang"], x["reverse"]): x for x in data}
        ranks = list(dict.fromkeys(x["rank"] for x in data))
        assert len(ranks) == info["families"] == 128 and len(by) == len(data) == 512
        indicators = {}
        for name, model in info["readers"].items():
            for route, cases in model["operations"].items():
                for view, score in cases.items():

                    def take(label, key):
                        row = by[key]
                        return row["answers"][label]["scores"][route][view]

                    counts = Counter()
                    for k in by:
                        p = take(name, k)
                        counts.update(
                            [field for field in score["questions"] if p[field]]
                        )
                    assert all(counts[f] == n for f, n in score["questions"].items())
                    hit = np.array(
                        [
                            [
                                min(
                                    int(take(name, (i, lang, r))["good"])
                                    for r in (True, False)
                                )
                                for lang in ["en", "zh"]
                            ]
                            for i in ranks
                        ]
                    )
                    assert hit.sum(0).tolist() == [
                        score["pairs"][lang] for lang in ["en", "zh"]
                    ]
                    assert (
                        hit.prod(1).sum() == score["joint"]
                        and hit.sum() == score["total"]
                    )
                    indicators[route, view, name] = hit
                    tables += 1
        for route, contrasts in info["deltas"].items():
            for k, test in contrasts.items():
                first, second = k.split("-")
                x = (
                    indicators[route, "clear", first]
                    - indicators[route, "clear", second]
                )
                delta(x, test)
                intervals += 1
                if group == "fresh":
                    tags = np.array([by[i, "en", False]["tag"] for i in ranks])
                    assert set(Counter(tags).values()) == {8}
                    alt = np.array([x[tags == i].sum(0) / 8 for i in range(16)])
                    np.testing.assert_allclose(alt, test["by_form"])
                    delta(alt, test["wording"])
                    intervals += 1
    b = json.loads(read(PUBLIC / "browser.json", BROWSER))
    assert b["result"] == RESULT
    op = b["operations"]["explicit"]
    folder = PRIVATE / "browser/explicit"
    actions = json.loads(read(folder / "checks.json", op["ledger"]))["rows"]
    pairs = {}
    for i, r in enumerate(actions):
        key = f"case-{i//2:02d}-{i%2}"
        log = read(folder / (key + ".jsonl"), r["wire"])
        obj = json.loads(log.splitlines()[-1])
        assert obj["event"] == "done"
        a = obj["drawing"]["answer"]
        if a is None:
            assert r["answer"] is None and not r["exact"]
        else:
            assert (
                sha256(b64decode(a["value"], validate=True)).hexdigest() == r["answer"]
            )
        pairs.setdefault(r["subject"], []).append(r["exact"])
    assert len(pairs) == 12 and all(len(v) == 2 for v in pairs.values())
    assert sum(all(v) for v in pairs.values()) == op["pairs"] and all(pairs["水"])
    report = dict(
        result=RESULT,
        browser=BROWSER,
        tables=tables,
        intervals=intervals,
        verified=len(rows),
        original_responses=len(actions),
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    dest = PUBLIC / "recount.json"
    raw = (json.dumps(report, sort_keys=True, indent=2) + chr(10)).encode()
    if dest.exists():
        assert dest.read_bytes() == raw
    else:
        dest.write_bytes(raw)
    print(tables, intervals, sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
