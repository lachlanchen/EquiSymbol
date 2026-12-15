"""Natural title selection without using an image reader, model, answers or page index."""

from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
from pathlib import Path
from time import perf_counter
from unicodedata import name
import re
import sys

import numpy as np

from . import questions as raw
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_deictic import picture
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio

DESIGN = raw.PUBLIC / "titles.json"
CLAIMS = raw.PRIVATE / "targets.json"
POINTER = Path("models/glyph-stream/access/subject.safetensors")
OLD = Path("evidence/stream-v1/illustrated/referents")
DATA = Path(".local/stream-v1/illustrated/referents")
DOCS = {
    "books": "085b948df262d4357c1130841298bdb0346379fa429c2c4a382db7b0acab811b",
    "interventions": "d6cb5df004a83bd31d34f008e978d825b9fad03abc244bc8d075377583ed86ac",
    "insertion/training": "1120bc2183204a7fb8332128ef40699fa867093bf0ec2501160a883bc8e641e5",
    "insertion/retention/fit": "445492104635bd215238f2bb979965dbc502e73f2639f61593765261e8a2f0e0",
}
ORIGINAL = "54c9ff488ea7886f187a990b276652d4357b42192db8f94ec487662b0ac4d17e"
STRATA = ("han", "compound", "english")
U = r"[\u3400-\u4dbf\u4e00-\u9fff]"
LATIN = r"[a-zA-Z]"
UNIT = re.compile(U + "+")
QUOTED = re.compile(r"""[A-Za-z](?:[a-zA-Z '\u2019-]{0,22})[a-zA-Z]""")


def h(s):
    return sha256(s.encode("utf8")).hexdigest()


def candidate(site, t):
    if len(t) < 12 or len(t) > 156 or not t.isprintable() or t.strip() != t or "  " in t:
        return "title_format"
    if any(
        name(c, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
        and not UNIT.fullmatch(c)
        for c in t
    ):
        return "other_ideograph"
    if site == "chinese":
        runs = list(UNIT.finditer(t))
        if len(runs) != 1 or len(runs[0].group()) > 8:
            return "han_runs"
        i, j = runs[0].span()
        kind = "han" if j == i + 1 else "compound"
    elif site == "english":
        marks = [i for i, c in enumerate(t) if c in '"“”']
        if len(marks) != 2 or (t[marks[0]], t[marks[1]]) not in (('"', '"'), ("“", "”")):
            return "quotes"
        i, j = marks[0] + 1, marks[1]
        if not QUOTED.fullmatch(t[i:j]) or UNIT.search(t):
            return "inside"
        kind = "english"
    else:
        raise ValueError(site)
    if len(re.findall(LATIN, t[:i] + t[j:])) < 5:
        return "outside"
    value = t[i:j].casefold()
    low = t.casefold()
    if low.find(value) != low.rfind(value):
        return "duplicate"
    return kind, i, j


def original_banks():
    if not __debug__ or sha(POINTER) != ORIGINAL:
        raise ValueError("Pointer mismatch")
    doc = {}
    for k, pin in DOCS.items():
        f = OLD / (k + ".json")
        assert sha(f) == pin
        doc[k] = read(f)
    tables = {
        "books/fit.npz": doc["books"]["parts"]["fit"]["sha256"],
        "books/supplement.npz": doc["interventions"]["extra"]["sha256"],
        **{
            "interventions/" + n: p
            for n, p in doc["interventions"]["artifacts"].items()
            if not n.startswith("dev")
        },
        **{"insertion/" + n: p for n, p in doc["insertion/training"]["files"].items()},
    }
    for k, p in tables.items():
        if sha(DATA / k) != p:
            raise ValueError("bank " + k)
    return tables


def planes():
    return np.concatenate([np.load(DATA / d / "plane.npy") for d in ("interventions", "insertion")])


def queries(pin):
    if not __debug__ or sha(raw.PLAN) != raw.PLAN_SHA or sha(raw.SOURCES) != pin:
        raise ValueError("Source pins")
    pins = read(raw.SOURCES)
    assert pins["implementation"] == sha(raw.__file__) and pins["source"] == raw.PLAN_SHA
    found = set()
    stats = Counter()
    for file, info in pins["responses"].items():
        p = raw.PAGES / file
        assert sha(p) == info["saved"]
        z = read(p)
        site = z["query"]["site"]
        assert z["metadata"] | {"saved": info["saved"]} == info
        for item in z["data"]:
            stats["fetched"] += 1
            number = item["question_id"]
            if (site, number) in found:
                stats["repeated_post"] += 1
                continue
            found.add((site, number))
            yield site, item, file, stats


def screen(items, joint, features):
    # A collision in training space is treated as possible exposure.
    rev = {}
    for k, x in enumerate(features):
        key = x.tobytes()
        if key in rev:
            raise ValueError("ambiguous training key")
        rev[key] = k
    ids = {}
    cells = {}
    records = []
    pending = defaultdict(list)
    for site, item, where, stats in items:
        t = unescape(item["title"])
        pick = candidate(site, t)
        if isinstance(pick, str):
            stats[pick] += 1
            continue
        for c in set(t) - cells.keys():
            glyph = joint.alphabet.spelling.cell(c)
            cells[c] = glyph if joint.known(glyph) == c else None
            ids[c] = rev.get(picture(glyph).astype("<f4").tobytes(), -1)
        if any(cells[c] is None for c in t):
            stats["unsupported"] += 1
            continue
        k, i, j = pick
        p = joint.alphabet.spelling.render(t.encode()).strip_labels()
        assert len(p) == len(t) and p == Folio(tuple(cells[c] for c in t)).strip_labels()
        assert all(joint.known(g) == c for g, c in zip(p.cells, t, strict=True))
        number = item["question_id"]
        rank = h(f"boundary-v1/{site}/{number}")
        a = [ids[c] for c in t]
        if -1 not in a:
            pending[np.array(a, dtype="<i4").tobytes()].append(rank)
        else:
            stats["outside_palette"] += 1
        record = dict(
            site=site,
            id=number,
            revision=item["last_edit_date"],
            created=item["creation_date"],
            license=item["content_license"],
            source=where,
            rank=rank,
            group=k,
            ink=p.fingerprint,
            question=h(t),
            target=h(t[i:j]),
            length=len(p),
            answer=Folio(p.cells[i:j]).fingerprint,
        )
        records.append(dict(record=record, text=t, left=i, right=j))
    return records, pending, stats


def exposures(pending):
    hits = set()
    counts = {}
    for f in ("books/fit.npz", "books/supplement.npz", "interventions/fit.npz", "insertion/matched.npz"):
        with np.load(DATA / f) as z:
            rows = z["row"]
            a = rows[:, 0]
            n = rows[:, 1 if f.startswith("insertion") else 2]
            assert n.min() >= 1 and n.max() <= 256
            for kind in ("intact", "shuffled") if f.startswith("insertion") else ("cells",):
                cells = z[kind]
                assert cells.dtype.str in ("<i4", "<u4")
                assert int((a + n).max()) <= len(cells)
                cells = cells.tobytes()
                count = 0
                for j in range(0, len(rows), 32768):
                    for u, v in zip(
                        (a[j : j + 32768] * 4).tolist(), (n[j : j + 32768] * 4).tolist(), strict=True
                    ):
                        matches = pending.get(cells[u : u + v])
                        if matches:
                            hits.update(matches)
                            count += 1
                counts[f + "/" + kind] = dict(rows=len(rows), intersections=count)
                del cells
        print("checked", f, flush=True)
    return hits, counts


def ranked(records, hits):
    selected = []
    seen = set()
    eligible = Counter()
    for key in STRATA:
        for e in sorted(records, key=lambda e: e["record"]["rank"]):
            x = e["record"]
            if x["group"] != key or x["rank"] in hits:
                continue
            label = e["text"][e["left"] : e["right"]].casefold()
            if label in seen:
                continue
            seen.add(label)
            eligible[key] += 1
            if eligible[key] <= 128:
                selected.append(e)
    return selected, eligible


def main(pin):
    start = perf_counter()
    root = cpu()
    if DESIGN.exists() or CLAIMS.exists():
        raise FileExistsError("Existing selection")
    bindings = original_banks()
    rows, pending, stats = screen(queries(pin), lexicon(), planes())
    print(dict(stats), len(rows), flush=True)
    hits, count = exposures(pending)
    entries, eligible = ranked(rows, hits)
    accounts = [e["record"] for e in entries]
    assert len(accounts) == len(set(x["rank"] for x in accounts)) == len(set(x["ink"] for x in accounts))
    assert len(set(x["target"] for x in accounts)) == len(accounts)
    cost = receipt(root, start)
    assert cost["seconds"] < 1800 and not cost["swap_bytes"]
    write(CLAIMS, entries)
    n = Counter(x["group"] for x in accounts)
    write(
        DESIGN,
        dict(
            plan=raw.PLAN_SHA,
            wire=pin,
            code=sha(__file__),
            prior=DOCS,
            bindings=bindings,
            parent=ORIGINAL,
            screen=stats,
            admitted=len(rows),
            exposures=count,
            overlap=len(hits),
            available=eligible,
            selected=n,
            qualified=all(n[k] >= 64 for k in STRATA),
            private=sha(CLAIMS),
            cases=accounts,
            cost=cost,
        ),
    )
    print(sha(DESIGN), dict(n), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
