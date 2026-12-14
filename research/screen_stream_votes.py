"""Source-only overlap flags for the paragraph diagnostic.

Every equal 64-character run contains a 32-character block aligned to a
multiple of 32 on the candidate side. Filter on those seeds, then require
a literal 64-character match extending the seed. This also works for the
last possible start in either string.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter
from zipfile import ZipFile
from radial.stream_codec import StreamCodec, START, END, LIMIT, USER, ASSISTANT, SOURCE, PICTURE
from radial.stream_dialogue import ID_MASK
from research import reserve_stream_votes as pool, scan_stream_votes as core, stream_turns as chats
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

src = pool.src
twin = src.twin
norm = src.norm
REPORT = pool.PUBLIC / "overlap.json"
SITES = pool.HERE / "overlap.json"
PRESERVED = chats.PUBLIC / "passage.json"
PACKED = "6ca09a8291c77c730b6eff5d09afa26407ceacc704b2d7dbad91b6486e4b5844"
ROOT = chats.LOCAL / "passage"
SQUAD = {
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}
HERE = "research/screen_stream_votes.py"
TRAIN = "49736910de494f51ca14a14351a9869f69b2fa2898baeb9a4ea5f9e5ec68677c"
STRIDE = 32


def bind():
    if sha(PRESERVED) != PACKED or {k: sha(Path(".local/squad") / k) for k in SQUAD} != SQUAD:
        raise ValueError("Different prior corpora")
    meta = read(PRESERVED)
    assert len(meta["files"]) == 8 and all(sha(ROOT / k) == s for k, s in meta["files"].items())
    for name in (
        "research/stream_turns.py",
        "models/glyph-stream/bytes.json",
        "radial/stream_codec.py",
        "radial/stream_dialogue.py",
    ):
        assert sha(name) == meta["inputs"][name]
    return dict(
        code=sha(HERE),
        packed=PACKED,
        training=TRAIN,
        squad=SQUAD,
        earlier=twin.sources(),
        variants=twin.bind()["dictionaries"],
    )


def extends(a, i, b, j):
    """Seed is known equal at (i,j) in two normalized strings."""
    left = 0
    while left < min(i, j, STRIDE) and a[i - left - 1] == b[j - left - 1]:
        left += 1
    if len(a) - i + left < 64 or len(b) - j + left < 64:
        return False
    return a[i - left : i - left + 64] == b[j - left : j - left + 64]


def machine():
    try:
        import ahocorasick
    except ModuleNotFoundError:
        sys.path.insert(0, str(twin.held.WORK / "deps"))
        import ahocorasick
    return ahocorasick.Automaton()


class Index:
    def __init__(self, pairs):
        self.asks = defaultdict(list)
        self.papers = defaultdict(list)
        self.families = defaultdict(list)
        self.pairs = [(norm(q), norm(p)) for q, p in pairs]
        anchors = defaultdict(list)
        for i, (q, p) in enumerate(self.pairs):
            assert q and p
            self.asks[q].append(i)
            self.papers[p].append(i)
            self.families[chats.key(q)].append(i)
            if len(p) >= 64:
                for j in range(0, len(p) - STRIDE + 1, STRIDE):
                    anchors[p[j : j + STRIDE]].append((i, j))
        self.anchor = machine()
        for k, v in anchors.items():
            self.anchor.add_word(k, v)
        if anchors:
            self.anchor.make_automaton()
        self.full = machine()
        for k in self.asks.keys() | self.papers.keys():
            self.full.add_word(k, (self.asks.get(k, ()), self.papers.get(k, ())))
        self.full.make_automaton()

    def scan(self, t):
        if len(t) < 64 or not len(self.anchor):
            return
        found = set()
        for end, points in self.anchor.iter(t):
            for i, j in points:
                if i not in found and extends(self.pairs[i][1], j, t, end + 1 - STRIDE):
                    found.add(i)
                    yield i

    def original(self, docs):
        query = set()
        paragraph = set()
        run = set()
        counts = Counter()
        for p in docs:
            text = norm(p["context"])
            counts["passages"] += 1
            paragraph.update(self.papers.get(text, ()))
            run.update(self.scan(text))
            for qa in p["qas"]:
                query.update(self.asks.get(norm(qa["question"]), ()))
                counts["questions"] += 1
        return dict(question=query, passage=paragraph, run=run), dict(counts)

    def episodes(self, episodes):
        query = set()
        paragraph = set()
        run = set()
        families = set()
        totals = Counter()
        for family, fields in episodes:
            families.update(self.families.get(family, ()))
            totals["episodes"] += 1
            for field in fields:
                totals["fields"] += 1
                text = norm(field)
                for _, (q, p) in self.full.iter(text):
                    query.update(q)
                    paragraph.update(p)
                run.update(self.scan(text))
        return dict(question=query, passage=paragraph, run=run, family=families), dict(totals)


def corpora(guard):
    yield "baidu-train", raw(read(src.RAW / "dureader-train.json")["data"])
    for name in SQUAD:
        yield "squad-" + name.split("-")[0], raw(read(Path(".local/squad") / name)["data"])
    for key in twin.PINS:
        docs = read(twin.raw(key))["data"]
        tag = key.split("/")[0] + "-" + ("dev" if "dev" in key else "train")
        if tag == "drcd-dev":
            yield tag, allowed(guard.filter_development(docs), guard, True)
        elif tag == "drcd-train":
            yield tag, allowed(raw(docs), guard, False)
        else:
            yield tag, raw(docs)
    for lang in ("en", "zh"):
        yield "xquad-" + lang, raw(pool.raw(lang))
    with ZipFile(twin.held.MLQA) as z:
        for split in ("dev", "test"):
            for a in ("en", "zh"):
                for b in ("en", "zh"):
                    path = f"MLQA_V1/{split}/{split}-context-{a}-question-{b}.json"
                    yield f"mlqa-{split}-{a}-{b}", raw(json.loads(z.read(path))["data"])


def raw(data):
    return (p for doc in data for p in doc["paragraphs"])


def allowed(paragraphs, guard, development):
    for p in paragraphs:
        if guard.overlaps(p["context"]):
            continue
        qs = []
        for q in p["qas"]:
            if guard.overlaps(q["question"]):
                continue
            if development and guard.rejects(dict(group="drcd", key=q["id"], p=p["context"])):
                continue
            qs.append({"question": q["question"]})
        yield dict(context=p["context"], qas=qs)


def lessons(guard, codec):
    """Reopen archived *inputs* and check each paired text digest at its original source."""
    report = twin.closed(TRAIN)
    forms = Counter(
        (row["corpus"], row["prompt"], row["passage"]) for row in twin.rows(report, "training")
    )
    assert sum(forms.values()) == 9608 + 20538
    ledger, _ = twin.old.rows()
    book = twin.old.prior.Data()
    counts = Counter()
    for item in ledger:
        rec = book.idx[int(item["old"]) - 1]
        offset = int(rec["tokens"])
        pieces = book.words[offset : offset + int(rec["m"])].tolist()
        q = twin.old.prior.prior.content(USER, pieces, codec)
        p = twin.old.prior.prior.content(PICTURE, pieces, codec)
        assert len(q) == int(item["question"]) and len(p) == int(item["page"])
        counts[int(item["task"])] += 1
        key = ("cmrc", twin.digest(q), twin.digest(p))
        if forms[key]:
            forms[key] -= 1
        yield dict(context=p, qas=[dict(question=q)])
    assert counts == {0: 57820, 1: 9622}
    for p in raw(read(twin.raw("drcd/DRCD_training.json"))["data"]):
        t = p["context"]
        if guard.overlaps(t):
            continue
        body = twin.digest(t)
        for qa in p["qas"]:
            if guard.overlaps(qa["question"]) or guard.rejects(dict(group="drcd", key=qa["id"], p=t)):
                continue
            key = ("drcd", twin.digest(qa["question"]), body)
            if forms[key]:
                forms[key] -= 1
                yield dict(context=t, qas=[dict(question=qa["question"])])
    assert not any(forms.values())


def incoming(encoded, codec):
    if encoded[0] != START or encoded[-1] != END:
        raise ValueError("Missing start or stop")
    cursor = 1
    fields = []
    while cursor < len(encoded):
        tag = encoded[cursor]
        end = encoded.index(END, cursor + 1)
        if tag == ASSISTANT:
            if not fields or end + 1 != len(encoded):
                raise ValueError("Expected one terminal answer")
            return fields
        if tag not in (USER, SOURCE, PICTURE) or end <= cursor + 1:
            raise ValueError("Unexpected field")
        tokens = encoded[cursor + 1 : end]
        if any(c >= LIMIT for c in tokens):
            raise ValueError("Nonprintable prompt")
        fields.append(codec.decode(tokens))
        cursor = end + 1
    raise ValueError("No answer field")


def episodes(codec, name, part):
    folder = ROOT / name
    records = chats.read_index(folder, part)
    data = chats.read_tokens(folder, part)
    meta = read(PRESERVED)["groups"][name]["added"][part]
    assert len(data) == meta["positions"] and len(records) == meta["episodes"]
    offset = 0
    for item in records:
        assert int(item["offset"]) == offset
        n = int(item["n"])
        yield bytes(item["family"]), incoming((data[offset : offset + n] & ID_MASK).tolist(), codec)
        offset += n
    assert offset == len(data)


def shape(hits, n):
    x = {i for i in hits if i < n}
    y = {i - n for i in hits if i >= n}
    assert all(0 <= i < n for i in x | y)
    return dict(original=len(x), reciprocal=len(y), either=len(x | y))


def main(pin, archive):
    start = perf_counter()
    cg = cpu()
    if REPORT.exists() or SITES.exists():
        raise ValueError("Preserve earlier analysis")
    previous = core.opened(archive, pin)
    pairs = core.candidates(pin)
    bindings = bind()
    full = core.doubled(pairs)
    n = len(pairs)
    total = set()
    counts = {}
    local = {}

    def record(name, events, stats):
        assert name not in counts
        all_hits = set().union(*events.values())
        total.update(all_hits)
        local[name] = {k: sorted(v) for k, v in events.items()}
        counts[name] = dict(
            **stats, flags={k: shape(v, n) for k, v in events.items()}, any=shape(all_hits, n)
        )
        print(name, counts[name]["any"]["either"], flush=True)

    for name in ("used", "short"):
        assert len(previous[name]) == 2 * n
        record("language-" + name, {name: {i for i, v in enumerate(previous[name]) if v}}, {})
    rejected = twin.held.Reject()
    record(
        "other",
        dict(
            earlier={
                i
                for i, (q, p) in enumerate(full)
                if rejected.check(q) is not None or rejected.check(p) is not None
            }
        ),
        {},
    )
    del rejected
    guard, _ = twin.protected()
    record(
        "reserved",
        dict(unavailable={i for i, (q, p) in enumerate(full) if guard.overlaps(q) or guard.overlaps(p)}),
        {},
    )
    index = Index(full)
    for name, docs in corpora(guard):
        record(name, *index.original(docs))
    codec = StreamCodec.load("models/glyph-stream/bytes.json")
    record("visual", *index.original(lessons(guard, codec)))
    for tag in ("search", "zhidao"):
        for split in ("fit", "dev"):
            record(f"{tag}-{split}", *index.episodes(episodes(codec, "dureader-" + tag, split)))
    strict = [i not in total and i + n not in total for i in range(n)]
    write(SITES, dict(locations=local, strict=strict))
    write(
        REPORT,
        dict(
            enrollment=pin,
            language=archive,
            bindings=bindings,
            questions=n,
            strict=sum(strict),
            paragraph_overlap=shape(total, n),
            checks=counts,
            details=sha(SITES),
            cost=receipt(cg, start),
        ),
    )
    print("strict", sum(strict), sha(REPORT), flush=True)


def released(pin, source, archive):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Require supervision overlap seal")
    info = read(REPORT)
    assert info["bindings"] == bind() and info["enrollment"] == source and info["language"] == archive
    assert info["details"] == sha(SITES)
    data = read(SITES)
    assert sum(data["strict"]) == info["strict"]
    return data


if __name__ == "__main__":
    main(*sys.argv[1:])
