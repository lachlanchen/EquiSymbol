"""Independent reconstruction from raw answer bytes and archived costs.
The contiguous-string test describes an exact-copy ceiling, not a semantic score.
"""

from collections import Counter
from pathlib import Path
import hashlib
import gzip
import unicodedata
import json
import sys
import time
import numpy as np

LOCAL = Path(".local/stream-v1/ancient")
STUDY = Path("evidence/stream-v1/ancient")
Q = STUDY / "questions"
RESULT = Q / "recount.json"
PINS = {
    "roster.json": "aa1161a35a3cf0fdb9286fcc09f51c5f3a3aecd18f8a1afe4427e8cf22e79249",
    "freeze.json": "190f0d6b6e69d287b389c4d3aafc4da38ebcc85b1ac2c067f4906a33f8aea17b",
    "reading/freeze.json": "0c915730f00a4ad890373642c071f4c6cc7eb979c17efd9b0d63a494f9e2fb9f",
    "questions/result.json": "9a1a4539e32d2e00cba79d2c536e304c5e49120cb1fc80de2509f16d24a1846a",
}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def load(path, expected, lines=False):
    b = path.read_bytes()
    if digest(b) != expected:
        raise ValueError("Changed source")
    return list(map(json.loads, gzip.decompress(b).splitlines())) if lines else json.loads(b)


def standard(txt):
    return "".join(unicodedata.normalize("NFKC", txt).split())


def score(a, b):
    a, b = (" ".join(t.casefold().split()) for t in (a, b))
    f = []
    for k in range(1, min(6, len(b)) + 1):

        def multisets(x):
            return Counter(zip(*(x[i:] for i in range(k))))

        c, d = multisets(a), multisets(b)
        overlap = sum(min(c[t], n) for t, n in d.items())
        f.append(5 * overlap / (4 * (len(b) + 1 - k) + max(0, len(a) + 1 - k)))
    return sum(f) / max(1, len(f))


def prefix_lengths(source, target):
    # For every suffix of target, longest prefix appearing in source.
    prev = [0] * (len(source) + 1)
    longest = []
    for letter in reversed(target):
        current = [prev[i + 1] + 1 if letter == v else 0 for i, v in enumerate(source)] + [0]
        longest.append(max(current))
        prev = current
    return max(longest, default=0)


def main(pin):
    if not __debug__ or pin != PINS["questions/result.json"] or RESULT.exists():
        raise ValueError("Need original result before checks")
    start = time.perf_counter()
    manifests = {z: load(STUDY / z, k) for z, k in PINS.items()}
    table = manifests["roster.json"]
    report = manifests["questions/result.json"]
    page = load(LOCAL / "test.json", table["private"]["test"])
    src = load(LOCAL / "test-predictions.jsonl.gz", manifests["freeze.json"]["rows"], True)
    learned = load(LOCAL / "reading/test.jsonl.gz", manifests["reading/freeze.json"]["rows"], True)
    names = table["cases"]["test"]
    ceiling = {}
    for i, ((q, answer, text, _), s, col, t) in enumerate(zip(page, names, src, learned, strict=True)):
        assert s["ordinal"] == i == t["ordinal"] == col["ordinal"]
        assert s["image"] == t["image"] == col["image"]
        for key, value in (("question", q), ("answer", answer), ("text", text)):
            assert s[key] == digest(value.encode())
        for k, z in [
            ("gold", text),
            ("old", col["old"]["text"]),
            ("columns", col["columns"]["text"]),
            ("index", t["answers"]["central"]["words"]),
        ]:
            a, b = standard(z), standard(answer)
            matching = prefix_lengths(a, b)
            alphabet = set(a)
            covered = sum(c in alphabet for c in b)
            assert (b in a) == (matching == len(b))
            ceiling.setdefault(k, []).append((matching, len(b), covered))
    address = load(Q / "answers.json", report["freeze"])
    evidence = load(LOCAL / "questions" / "grades.jsonl.gz", report["private"], True)
    [trials] = evidence
    assert not trials["skipped"]
    counts = {}
    n = 0
    for j, identity in enumerate(address["checks"]):
        stem = LOCAL / "questions" / ("%03d" % (j * 2))
        meta = load(stem.with_suffix(".json"), identity)
        assert meta["offset"] == j * 2 and meta["requests"] == address["requests"]
        raw = load(stem.with_suffix(".jsonl.gz"), meta["rows"], True)
        for entry in raw:
            i = entry["ordinal"]
            assert int(i / 2) == j
            arm = entry["arm"]
            ans = entry["output"]
            original = page[i][1]
            try:
                decoded = bytes.fromhex(ans["utf8_hex"]).decode("utf-8")
            except UnicodeDecodeError:
                decoded = None
            assert decoded == ans["generated_text"]
            valid = decoded is not None
            f = score(decoded, original) if valid else 0.0
            ended = ans["stop"] == "eos"
            strict = bool(valid and ended and standard(decoded) == standard(original))
            actual = f * ended
            target = trials["scores"][arm][i]
            assert (valid, ended, strict, actual) == (
                target["valid"],
                target["eos"],
                target["strict"],
                target["stopped"],
            )
            row = counts.setdefault(arm, [])
            assert len(row) == i
            row.append(actual)
            n += 1
    assert len(counts) == 14 and n == 96 * 14
    for k, v in counts.items():
        assert abs(report["conditions"][k]["stopped"] - sum(v) / len(v)) < 1e-12

    # Rebuild bootstrap means by multiplicities instead of gathering cases.
    picked = np.random.default_rng(20270103).integers(48, size=(10000, 48))
    freq = np.array([np.bincount(z, minlength=48) for z in picked])
    peak = 0
    for label, r in report["contrasts"].items():
        a, b = label.split("-")
        dif = np.subtract(counts[a], counts[b])
        values = (dif[::2] + dif[1::2]) / 2
        estimates = freq @ values / 48
        interval = np.percentile(estimates, [2.5, 97.5])
        peak = max(peak, max(abs(interval - r["interval"])))
        assert (sum(dif > 0), sum(dif < 0)) == (r["gains"], r["losses"])
    assert peak < 1e-12
    supplied = report["probability"]
    total = sum(u["targets"] for pair in trials["costs"] for u in pair)
    assert total == supplied["targets"]
    for k, goal in supplied["nats"].items():
        nats = sum(u[k] for pair in trials["costs"] for u in pair) / total
        assert abs(nats - goal) < 1e-12
    for k, target in supplied["assignment"].items():
        flips = [sum(v[k + "_other"] - v[k] for v in pair) for pair in trials["costs"]]
        assert target == dict(
            correct=sum(v > 1e-6 for v in flips),
            wrong=sum(v < -1e-6 for v in flips),
            ties=sum(abs(v) <= 1e-6 for v in flips),
        )

    def totals(rows):
        a, b, c = zip(*rows)
        return dict(
            n=len(rows),
            full_span=sum(x == y for x, y in zip(a, b)),
            longest_median=float(np.median(a)),
            full_alphabet=sum(x == y for x, y in zip(b, c)),
            covered=sum(c),
            answer=sum(b),
        )

    result = dict(
        public=PINS,
        script=digest(Path(__file__).read_bytes()),
        answers=n,
        intervals=len(report["contrasts"]),
        residual=peak,
        pairs=len(trials["costs"]),
        targets=total,
        descriptive={k: totals(v) for k, v in ceiling.items()},
        seconds=time.perf_counter() - start,
    )
    RESULT.write_text(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2) + "\n")
    print(digest(RESULT.read_bytes()), result["descriptive"])


if __name__ == "__main__":
    main(sys.argv[1])
