"""Private, complete-page enrolment for birth-year reading. No learned camera or reader."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
import re
import sys
from time import perf_counter
import fitz
import orjson

from research.column_phase_sources import pack, unpack, check, bounds
from research.stream_legend import ROOT, EVIDENCE, read, write, sha
from research.check_ilm_paper import resources

BOOK = Path.home() / "Downloads" / "Britannica Concise Encyclopedia.pdf"
ORIGINAL = "89b8f7c04882153790e34446e5d1b0703f756649c4ce844dbdfb287ab5a4b7f2"
PREVIEW = (32, 54, 635, 1074, 1451)
LABELS = ("fit", "dev", "test")
ROOT_FOLDER = ROOT / "ilm" / "book" / "biography"
HOME = EVIDENCE / "ilm" / "book" / "biography"
PLAN = HOME / "sources.md"
RECEIPT = HOME / "sources.json"
STYLE = "Futura-Bold"

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
DATE = re.compile(
    r"^\s*\(b\.\s*(?:(?:"
    + MONTH
    + r")(?:\s+(?:[1-9]|[12][0-9]|3[01]))?\s*,?\s+)?([12]\d{3})(?!\w|\s*[/\?]|\s*[-–]\d)"
)
INVERTED = re.compile(r"([A-Za-z][A-Za-z \-'.]*),\s*([A-Za-z(][A-Za-z \-'.()]*)")
PUNCTUATION = re.compile("[^a-z]+")


def code(x):
    return sha256(orjson.dumps(x, option=orjson.OPT_SORT_KEYS)).hexdigest()


def normalize(v):
    return PUNCTUATION.sub("", v.casefold())


def words(v):
    return " ".join(v.split())


def face(line):
    return [(c["c"], s["font"], s["color"], c) for s in line.get("spans", []) for c in s["chars"]]


def dark(rgb):
    return all(c <= 90 for c in int(rgb).to_bytes(3, "big"))


def name(text):
    inv = INVERTED.fullmatch(words(text))
    if inv is None:
        return None
    last, first = inv.groups()
    if not normalize(first) or not normalize(last):
        return None
    level = 0
    for c in text:
        if c == "(":
            level += 1
        if c == ")":
            level -= 1
        if level < 0 or level > 1:
            return None
    if level:
        return None
    key = words((first + " " + last).replace("(", "").replace(")", ""))
    return normalize(last), key


def mapped(part, page):
    scale = 1600 / page.rect.width
    result = []
    for mark, _, rgb, c in part:
        if mark.isspace():
            continue
        if c.get("synthetic", False) or not dark(rgb):
            return None
        rect = fitz.Rect(c["bbox"]) * page.rotation_matrix
        if rect.is_empty or not page.rect.contains(rect):
            return None
        result.append([scale * v for v in rect])
    return result


def parse(line, page, index):
    """Return one mutually exclusive reason per line, plus the original addresses."""
    atoms = face(line)
    start = next((i for i, v in enumerate(atoms) if not v[0].isspace()), len(atoms))
    a = atoms[start:]
    if not a or a[0][1] != STYLE or not dark(a[0][2]):
        return "other", None
    n = next((i for i, (v, k, _, __) in enumerate(a) if k != STYLE and not v.isspace()), len(a))
    h = "".join(v[0] for v in a[:n])
    body = "".join(v[0] for v in a[n:])
    if not body.startswith("(b."):
        return "no_direct_birth", None
    parsed = name(h)
    if not parsed:
        return "outside_name_form", None
    if sum(not c.isspace() for c in h) > 24:
        return "long_name", None
    matched = DATE.match(body)
    if not matched:
        return "no_certain_year", None
    if re.match(r"^\s*(?:or|to|BC)\b", body[matched.end(1) :], re.I):
        return "uncertain", None
    j, k = matched.span(1)
    head = mapped(a[:n], page)
    when = mapped(a[n + j : n + k], page)
    if not head or not when or len(when) != 4:
        return "invalid_glyphs", None
    first, second = bounds(head), bounds(when)
    if not all(x[0] < x[2] and x[1] < x[3] for x in (first, second)) or first[2] > second[0]:
        return "overlap", None
    if max(first[1], second[1]) >= min(first[3], second[3]):
        return "different_line", None
    surname, key = parsed
    leaf = page.number + 1
    return "admitted", dict(
        id=code([ORIGINAL, leaf, index, start, n, j, k]),
        leaf=leaf,
        line=list(index),
        surname=surname,
        full=normalize(key),
        query=key,
        title=words(h),
        answer=matched[1],
        heading_box=first,
        heading_cells=head,
        date_box=second,
        date_cells=when,
        heading_offsets=[start, n + start],
        year_offsets=[start + n + j, start + n + k],
    )


def scan(document):
    rejected = Counter()
    all_items = []
    exclusions = {}
    for pg in document:
        i = pg.number + 1
        if i in PREVIEW:
            continue
        found = []
        for j, b in enumerate(pg.get_text("rawdict", flags=0)["blocks"]):
            for k, lane in enumerate(b.get("lines", [])):
                status, v = parse(lane, pg, (j, k))
                rejected[status] += 1
                if v is not None:
                    found.append(v)
        if found:
            # A compact concatenation of all publisher text. This also
            # excludes many accidental substrings across word boundaries.
            exclusions[i] = normalize(pg.get_text("text", flags=0)) + "".join(
                v["full"] + v["surname"] for v in found
            )
            all_items.extend(
                sorted(found, key=lambda v: (v["heading_box"][0], v["heading_box"][1], v["id"]))
            )
        if i % 100 == 0:
            print(i, len(all_items), flush=True)
    return rejected, all_items, exclusions


def group(items):
    parent = {v["leaf"]: v["leaf"] for v in items}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(a, b):
        x, y = root(a), root(b)
        parent[max(x, y)] = min(x, y)

    keys = {}
    for x in items:
        p = x["leaf"]
        for k in ("surname", "full"):
            join(p, keys.setdefault((k, x[k]), p))
    members = defaultdict(list)
    for leaf in sorted(parent):
        members[root(leaf)].append(leaf)
    groups = {}
    split = {}
    for leaves in members.values():
        tag = code(["print relations 20261231", ORIGINAL, leaves])
        r = (20 * int(tag, 16)) // (1 << 256)
        for i in leaves:
            groups[i] = tag
            split[i] = LABELS[(r >= 14) + (r >= 17)]
    return groups, split


def assign(items, all_text):
    groups, split = group(items)
    unique = Counter(s["full"] for s in items)
    admit = [v for v in items if unique[v["full"]] == 1]
    rejected = Counter(ambiguous=len(items) - len(admit))
    buckets = defaultdict(list)
    for v in admit:
        buckets[split[v["leaf"]], len(v["query"])].append(v)
    lengths = {p: sorted(set(n for p1, n in buckets if p1 == p)) for p in LABELS}
    requests = defaultdict(list)
    for subject in admit:
        p = subject["leaf"]
        part = split[p]

        def ranks():
            for delta in sorted({abs(n - len(subject["query"])) for n in lengths[part]}):
                eligible = []
                for n in lengths[part]:
                    if abs(n - len(subject["query"])) != delta:
                        continue
                    for other in buckets[part, n]:
                        if groups[p] != groups[other["leaf"]] and other["surname"] not in all_text[p]:
                            eligible.append(other)
                if eligible:
                    yield min(eligible, key=lambda other: code(["absent", subject["id"], other["id"]]))
                    break

        foil = next(ranks(), None)
        if foil is None:
            rejected["no_foil"] += 1
            continue
        requests[p].append(
            dict(subject, negative=foil["query"], negative_id=foil["id"], negative_leaf=foil["leaf"])
        )
    rejected["pages_ambiguous"] = len(set(groups) - {s["leaf"] for s in admit})
    rejected["pages_no_foil"] = len({s["leaf"] for s in admit} - set(requests))
    material = {s: [] for s in LABELS}
    for leaf in sorted(requests):
        people = requests[leaf]
        for i, r in enumerate(people):
            r["donor"] = people[(i + 1) % len(people)]["id"] if len(people) > 1 else None
        material[split[leaf]].append(
            dict(page=leaf, group=groups[leaf], split=split[leaf], entries=people)
        )
    return material, rejected


def summarize(material, absent):
    report = {}
    history = set()
    for split, pages in material.items():
        choices = [q for v in pages for q in v["entries"]]
        gold = {q["id"]: q for q in choices}
        years = {q["answer"] for q in choices}
        if split == "fit":
            history = years
        matched = [q for q in choices if q["donor"]]
        check(
            len(gold) == len(choices) and len(set(q["full"] for q in choices)) == len(choices),
            "repeated name",
        )
        for v in pages:
            check(v["split"] == split, "cohort")
            for q in v["entries"]:
                check(
                    q["surname"] in absent[v["page"]]
                    and q["leaf"] == v["page"]
                    and (q["donor"] is None or gold[q["donor"]]["leaf"] == v["page"]),
                    "source and partner",
                )
                check(
                    normalize(q["negative"]) not in absent[v["page"]]
                    and q["negative_leaf"] != v["page"],
                    "foil",
                )
        changes = [abs(len(q["query"]) - len(q["negative"])) for q in choices]
        report[split] = dict(
            entries=len(choices),
            pages=len(pages),
            groups=len(set(p["group"] for p in pages)),
            multiple_pages=sum(len(p["entries"]) > 1 for p in pages),
            multiple_entries=len(matched),
            changed_year=sum(gold[q["donor"]]["answer"] != q["answer"] for q in matched),
            dates=len(years),
            new_dates=len(years - history),
            new_date_questions=sum(q["answer"] not in history for q in choices),
            longer_queries=sum(len(q["query"]) > 24 for q in choices),
            different_lengths=sum(v > 0 for v in changes),
            max_delta=max(changes, default=0),
        )
    pairs = {}

    def values(split, k):
        return (
            {q[k] for q in material[split]}
            if k in ("page", "group")
            else {q[k] for p in material[split] for q in p["entries"]}
        )

    for j, x in enumerate(LABELS):
        for y in LABELS[j + 1 :]:
            shared = {
                k: len(values(x, k) & values(y, k)) for k in ("page", "group", "full", "surname", "id")
            }
            check(not any(shared.values()), "partition identity leak")
            pairs[x + "/" + y] = shared
    return report, pairs


def private(label, kind):
    check(label in LABELS and kind in ("references", "inputs"), "file key")
    return ROOT_FOLDER / (label + "." + kind + ".jsonl.gz")


def project(p):
    return dict(
        page=p["page"],
        group=p["group"],
        split=p["split"],
        cases=[
            {k: q[k] for k in ("id", "query", "negative", "negative_id", "donor")} for q in p["entries"]
        ],
    )


def bindings(pin):
    check(sha(PLAN) == pin and sha(BOOK) == ORIGINAL, "edition")
    return dict(
        protocol=pin,
        code=sha(Path(__file__)),
        book=ORIGINAL,
        fitz=fitz.VersionBind,
        excluded=list(PREVIEW),
    )


def certified(pin):
    check(sha(RECEIPT) == pin, "data receipt")
    data = read(RECEIPT)
    b = data["bindings"]
    check(b == bindings(b["protocol"]), "source bindings")
    check(data["qualified"], "insufficient data")
    return data


def inputs(pin, label, *, training=False):
    if training and label != "fit":
        raise ValueError("Only training labels can enter a reader")
    state = certified(pin)
    path = private(label, "references" if training else "inputs")
    check(state["files"][path.name] == sha(path), "roster")
    yield from unpack(path)


def run(pin):
    start = perf_counter()
    check(not RECEIPT.exists() and not ROOT_FOLDER.exists(), "preserve historical data")
    adm = resources()
    check(
        len(os.sched_getaffinity(0)) == 1 and adm["max"] <= 5 << 30 and adm["swap.max"] == 0,
        "resource admission",
    )
    bind = bindings(pin)
    with fitz.open(BOOK) as doc:
        check(len(doc) == 2146, "source pages")
        counts, found, exclusions = scan(doc)
    assembled, rejected = assign(found, exclusions)
    lengths, overlaps = summarize(assembled, exclusions)
    ROOT_FOLDER.mkdir(parents=True, exist_ok=False)
    assets = {}
    for label in LABELS:
        for kind in ("references", "inputs"):
            p = private(label, kind)
            raw = assembled[label]
            rows = [project(s) for s in raw] if kind == "inputs" else raw
            pack(p, rows)
            check(code(rows) == code(list(unpack(p))), "roundtrip")
            assets[p.name] = sha(p)
    qualified = lengths["fit"]["entries"] >= 300 and all(
        lengths[k]["entries"] >= 60 and lengths[k]["pages"] >= 40 for k in ("dev", "test")
    )
    duration = perf_counter() - start
    data = resources()
    check(data["swap.peak"] == 0 and duration < 2700, "resource accounting")
    write(
        RECEIPT,
        dict(
            bindings=bind,
            files=assets,
            scanned=2146 - len(PREVIEW),
            lines=counts,
            drops=rejected,
            counts=lengths,
            overlap=overlaps,
            qualified=qualified,
            cost=dict(seconds=duration, **data),
        ),
    )
    print(sha(RECEIPT), lengths, qualified)


if __name__ == "__main__":
    run(*sys.argv[1:])
