"""Produce aligned Chinese prints from original supervision. No model calls.

The two private development files have separate lifetimes. Only the pictures
and anonymous source addresses are consumed by the emitter. The labels stay
closed until all arms, original and alternative images, and erasures exist.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import sys
from time import perf_counter
import unicodedata
from zipfile import ZipFile

from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont

from radial.stream_folio import Folio
from radial.stream_selection_input import intervals
from research import (
    prepare_stream_pointer as old,
    marks_stream_visual_selection as paint,
    stream_held as held,
    stream_reply_roster as tests,
    enroll_stream_links as links,
    reserve_stream_glance as roster,
    stream_page_quotation as material,
)
from research.vision_paths import ilm_root
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

PUBLIC = roster.PUBLIC / "parallel"
PRIVATE = roster.PRIVATE / "parallel"
PLAN = PUBLIC / "plan.md"
METHOD = "86304ea63fd6e92daa408821ac5440be011d9ac851d50110bb859a3fafa7f083"
REPORT = PUBLIC / "enrollment.json"
LOCAL = PRIVATE / "corpora"
HERE = "research/enroll_stream_parallel.py"
SOURCE = "c10c8fdd730f0262a3a13292f19edd450891bf3061abaf3f9a2091d5671e21c5"
GUARD = "f5d54721c11c3529d59e63ec39f05d0523d0de094d9a24562e68cb7d55a7ae9c"
EXTRA = {
    "teach": (
        "NotoSerifCJK-SemiBold.ttc",
        2,
        "b313b12c4ca6bffd67fced7ace2050bc70c9d6768327157636f8cef7d5aa2c8d",
    ),
    "eval": (
        "NotoSansCJK-Light.ttc",
        3,
        "872def437cf8b9c41bf1736da891e34a8c25b764c0c4a51418d3745570660f42",
    ),
}
PINS = {
    "drcd/DRCD_training.json": "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a",
    "drcd/DRCD_dev.json": "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928",
    "cmrc2018/cmrc2018_train.json": "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    "cmrc2018/cmrc2018_dev.json": "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
}
CODE = (
    HERE,
    "research/prepare_stream_pointer.py",
    "research/vision_paths.py",
    "research/stream_held.py",
    "research/stream_reply_roster.py",
    "research/marks_stream_visual_selection.py",
    "research/enroll_stream_links.py",
    "research/reserve_stream_glance.py",
    "research/stream_page_quotation.py",
    "research/stream_exam_kit.py",
    "radial/stream_selection_input.py",
    "radial/stream_folio.py",
    "research/stream_legend.py",
    "research/emit_stream_inline.py",
)


def digest(x):
    return sha256(x.encode("utf8")).hexdigest()


def bind():
    if not __debug__ or sha(PLAN) != METHOD or sha(material.DOC) != SOURCE:
        raise ValueError("Unknown enrollment")
    return dict(
        method=METHOD,
        source=SOURCE,
        code={k: sha(k) for k in CODE},
        dictionaries={k: sha(links.DIC / k) for k in ["STCharacters.txt", "TSCharacters.txt"]},
        fonts={
            **{x[0]: x[1] for x in (paint.REGULAR, paint.TEACH)},
            **{x[0]: x[2] for x in EXTRA.values()},
        },
    )


def raw(k):
    return ilm_root() / "data/raw" / k


def protected():
    # Only the official exclusion interface has access to the reservation.
    path = ilm_root() / "scripts/span_reservation.py"
    if sha(path) != GUARD:
        raise ValueError("Reservation interface changed")
    spec = spec_from_file_location("reservation", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reservation(), module.normalized


def sources():
    if any(sha(raw(k)) != v for k, v in PINS.items()):
        raise ValueError("Changed corpus")
    others = {
        "xquad": (
            held.RAW / "xquad.zh.json",
            "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835",
        ),
        "languages": (held.LOCK, "ce9750d473bf9cea746924a9a3ef83fe6eeaaff630d6d7ec2b5c48ec6e6857e7"),
        "mlqa": (held.MLQA, "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8"),
    }
    if any(sha(f) != s for f, s in others.values()):
        raise ValueError("Missing exclusion data")
    old.signed(read(material.DOC)["bindings"]["source"])
    return PINS | dict(guard=GUARD, **{k: s for k, (_, s) in others.items()})


def turn():
    changes = links.variants()
    assert len(changes) == 3679
    table = str.maketrans(changes | {b: a for a, b in changes.items()})
    assert len(table) == 2 * len(changes)
    return table


class Second(paint.Face):
    def __init__(self, kind):
        name, idx, pin = EXTRA[kind]
        path = paint.FONTS / name
        if sha(path) != pin:
            raise ValueError("Changed print")
        with TTFont(path, fontNumber=idx, lazy=True) as f:
            self.vocab = {i for i, g in f.getBestCmap().items() if f.getGlyphID(g)}
        self.font = ImageFont.truetype(str(path), 28, index=idx, layout_engine=ImageFont.Layout.BASIC)
        self.cell = lru_cache(maxsize=32000)(self.draw)


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


class Screen:
    """Index normalized held titles, questions, passages and all 64-grams.

    Python's salted hash is a compact negative filter only. A positive match
    is confirmed against a complete window. No hash is exported as a key.
    """

    def __init__(self, norm):
        self.norm = norm
        self.titles = set()
        self.questions = set()
        self.pages = set()
        self.windows = set()

    def add(self, title, q, p):
        if title:
            self.titles.add(self.norm(title))
        if q:
            self.questions.add(self.norm(q))
        s = self.norm(p)
        if s not in self.pages:
            self.pages.add(s)
            self.windows.update(hash(s[j : j + 64]) for j in range(len(s) - 63))

    @lru_cache(64000)
    def hit(self, p):
        s = self.norm(p)
        if s in self.pages:
            return "paragraph"
        for j in range(len(s) - 63):
            sub = s[j : j + 64]
            if hash(sub) in self.windows and any(sub in x for x in self.pages):
                return "window"
        return None

    def match(self, title, questions, p):
        if title and self.norm(title) in self.titles:
            return "title"
        if any(self.norm(x) in self.questions for x in questions):
            return "question"
        return self.hit(p)


def old_pairs():
    # A quarter of the old prompts carried an instruction before the question.
    # Test the underlying question as well as the whole input against exclusions.
    docs = defaultdict(list)
    for art in read(raw("cmrc2018/cmrc2018_train.json"))["data"]:
        for p in art["paragraphs"]:
            for q in p["qas"]:
                docs[normalize(p["context"])].append((q, art["title"]))
    ledger, _ = old.rows()
    assert np.bincount(ledger["task"]).tolist() == [57820, 9622]
    labels = np.fromfile(old.DIR / "positions", "<u4")
    codec, _ = old.prior.prior.language()
    book = old.prior.Data()
    for r in ledger[ledger["task"] == 1]:
        a = book.idx[int(r["old"]) - 1]
        x = int(a["tokens"])
        pieces = book.words[x : x + int(a["m"])].tolist()
        q = old.prior.prior.content(old.prior.USER, pieces, codec)
        p = old.prior.prior.content(old.prior.PICTURE, pieces, codec)
        assert len(q) == int(r["question"]) and len(p) == int(r["page"])
        j = int(r["start"])
        sites = labels[j : j + int(r["count"])].tolist()
        s, k = divmod(sites[0], 96)
        word = p[s : s + k + 1]
        assert intervals(list(map(ord, p)), list(map(ord, word))).tolist() == sites
        match = [
            (t["question"], title)
            for t, title in docs[normalize(p)]
            if normalize(q).endswith(normalize(t["question"]))
            and any(normalize(a["text"]) == normalize(word) for a in t["answers"])
        ]
        title = max(match, key=lambda e: len(e[0]))[1] if match else docs[normalize(p)][0][1]
        yield dict(
            corpus="cmrc",
            title=title,
            key=str(int(r["example"])),
            raw=[m[0] for m in match] or [q.rsplit("\n", 1)[-1]],
            attested=bool(match),
            q=q,
            p=p,
            sites=sites,
        )


def addresses(p, answers, training):
    found = []
    for a in answers[:1] if training else answers:
        word = a["text"]
        if not 1 <= len(word) <= 96 or word not in p:
            continue
        start = a["answer_start"]
        if training and (start < 0 or p[start : start + len(word)] != word):
            continue
        for v in intervals(list(map(ord, p)), list(map(ord, word))).tolist():
            if v not in found:
                found.append(v)
    return found


def immutable(rows, screen):
    for title, p in rows:
        for q in p["qas"]:
            screen.add(title, q["question"], p["context"])


def named(raws):
    for a in raws:
        for p in a["paragraphs"]:
            yield a["title"], p


def drcd(pars, training):
    for title, record in pars:
        p = record["context"]
        for qa in record["qas"]:
            q = qa["question"]
            yield dict(
                corpus="drcd",
                key=qa["id"],
                title=title,
                q=q,
                p=p,
                raw=[q],
                sites=addresses(p, qa["answers"], training) if len(p) <= 960 else [],
            )


def physical_ok(x, sites):
    return all(
        set(intervals(x, x[i // 96 : i // 96 + i % 96 + 1]).tolist())
        == set(
            v for v in sites if x[v // 96 : v // 96 + v % 96 + 1] == x[i // 96 : i // 96 + i % 96 + 1]
        )
        for i in sites
    )


def close(s, sites):
    # A physical collision can make two distinct literal references indistinguishable.
    # Retain development items even in that case, using the old sites only.
    words = {s[i // 96 : i // 96 + i % 96 + 1] for i in sites}
    return all(
        set(intervals(list(map(ord, s)), list(map(ord, w))).tolist()).issubset(sites) for w in words
    )


class Pictures:
    def __init__(self, folder, training, conversion):
        self.folder = folder
        self.training = training
        self.palette = roster.Palette()
        kind = "teach" if training else "eval"
        self.faces = [paint.Face(kind), Second(kind)]
        self.convert = conversion
        self.seen = set()
        self.total = Counter()

    @lru_cache(30000)
    def cell(self, j, c):
        g = self.faces[j].cell(c)
        if g is None:
            return None
        return self.palette.add(Folio((g,)))[0] + 1

    def add(self, rec, counter, notes=None):
        q, p, sites = rec["q"], rec["p"], rec["sites"]
        key = rec["corpus"], rec["key"]
        assert key not in self.seen
        self.seen.add(key)
        if not p or not q or len(p) + len(q) > 960:
            counter["length"] += 1
            return None
        if not sites:
            counter["no_literal_address"] += 1
            return None
        assert close(p, sites)
        alt = p.translate(self.convert)
        assert alt.translate(self.convert) == p
        changed = sum(a != b for a, b in zip(p, alt))
        a = [self.cell(0, c) for c in q]
        b = [self.cell(0, c) for c in p]
        d = [self.cell(1, c) for c in alt]
        if any(None in x for x in (a, b, d)):
            counter["missing_outline"] += 1
            return None
        if not (physical_ok(b, sites) and physical_ok(d, sites)):
            if self.training:
                counter["ambiguous_print"] += 1
                return None
            self.total["indistinguishable_dev_positions"] += 1
        self.total.update(
            cells=2 * (len(p) + len(q)),
            changed=changed,
            any_change=int(changed > 0),
            views=2,
            questions=1,
            sites=len(sites),
        )
        counter["accepted"] += 1
        result = dict(
            uid=digest("/".join(key)),
            corpus=rec["corpus"],
            article=digest(normalize(rec["title"])),
            prompt=digest(q),
            passage=digest(p),
            question=a,
            original=b,
            alternate=d,
            changed=changed,
        )
        if self.training:
            result["sites"] = sites
        else:
            result["earlier_supervision"] = notes
        return result

    def finish(self):
        target = LOCAL / (self.folder + ".zip")
        self.palette.export(target)
        with ZipFile(target) as z:
            assert roster.restore(z) == self.palette.cells
        return dict(files={target.name: sha(target)}, unique=len(self.palette.cells), **self.total)


def check_one(rec, guard, checks, index, table):
    q, p = rec["q"], rec["p"]
    candidates = list(dict.fromkeys([q, *rec["raw"]]))
    if any(guard.overlaps(x) for x in candidates):
        return "reserved"
    for j, s in enumerate(dict.fromkeys((p, p.translate(table)))):
        if guard.rejects(dict(group=rec["corpus"], key=rec["key"], p=s)):
            return "reserved"
        for name, screen in checks.items():
            what = screen.match(rec["title"], candidates, s)
            if what:
                return name + "_" + what + ("_alt" if j else "")
        if rec["corpus"] == "drcd":
            if index(s) or any(index(x) for x in candidates):
                return "prior_exclusion" + ("_alt" if j else "")
    return None


def prepare(pin):
    start = perf_counter()
    cg = cpu()
    if pin != METHOD or REPORT.exists():
        raise ValueError("Need the original registration, once")
    bindings = bind()
    corpus = sources()
    guard, norm = protected()
    table = turn()
    # Keep the official reporting paragraphs intact. Count rejections before rendering.
    development = read(raw("drcd/DRCD_dev.json"))["data"]
    protected_rows = sum(len(p["qas"]) for _, p in named(development))
    accepted = [(a["title"], p) for a in development for p in guard.filter_development([a])]
    dfilter = Screen(norm)
    immutable(named(development), dfilter)
    external = Screen(norm)
    for other in (
        held.exam("mlqa-zh"),
        tests.xquad("zh"),
        read(raw("cmrc2018/cmrc2018_dev.json"))["data"],
    ):
        immutable(named(other), external)
    screens = dict(drcd_dev=dfilter, external=external)
    reject = held.Reject()
    test = lru_cache(maxsize=20000)(reject.check)
    counters = {k: Counter() for k in ("cmrc", "drcd", "development")}
    counters["development"].update(
        requests=protected_rows, reserved=protected_rows - sum(len(p["qas"]) for _, p in accepted)
    )
    print("inputs screened", len(accepted), flush=True)
    previous = Screen(norm)
    # Independently cover every original old Chinese input, even a source
    # that cannot be re-attested with its archived answer.
    folder = LOCAL
    folder.mkdir(parents=True, exist_ok=False)
    training = Pictures("training", True, table)

    def train():
        for name, rows in (
            ("cmrc", old_pairs()),
            ("drcd", drcd(named(read(raw("drcd/DRCD_training.json"))["data"]), True)),
        ):
            ct = counters[name]
            for rec in rows:
                ct["requests"] += 1
                if name == "cmrc":
                    for q in (rec["q"], *rec["raw"]):
                        previous.add(rec["title"], q, rec["p"])
                    if not rec["attested"]:
                        ct["unattested"] += 1
                        continue
                reason = check_one(rec, guard, screens, test, table)
                if reason is not None:
                    ct[reason] += 1
                    continue
                item = training.add(rec, ct)
                if item is not None:
                    yield item
            print(name, dict(ct), flush=True)

    trainpin = save_rows(folder / "training.gz", train())
    meta = training.finish()
    assert counters["cmrc"]["requests"] == 9622
    dev = Pictures("development", False, table)
    labels = []
    articles = set()
    overlaps = Counter()
    paragraphs = {}

    def evaluate():
        for rec in drcd(accepted, False):
            ct = counters["development"]
            p = rec["p"]
            if guard.overlaps(rec["q"]) or guard.rejects(
                dict(group="drcd", key=rec["key"], p=p.translate(table))
            ):
                ct["reserved_other"] += 1
                continue
            what = previous.match(rec["title"], [rec["q"]], p)
            item = dev.add(rec, ct, what)
            if item is None:
                continue
            articles.add(item["article"])
            overlaps[what or "clear"] += 1
            paragraphs[item["passage"]] = p
            labels.append(dict(uid=item["uid"], sites=rec["sites"]))
            yield item

    devpin = save_rows(folder / "development.gz", evaluate())
    testmeta = dev.finish()
    assert len({x["uid"] for x in labels}) == len(labels) == testmeta["questions"]
    print("dev", dict(counters["development"]), len(articles), flush=True)
    keypin = save_rows(folder / "sites.gz", labels)
    parpin = save_rows(folder / "screen.gz", sorted(paragraphs.items()))
    files = (
        meta.pop("files")
        | testmeta.pop("files")
        | {"training.gz": trainpin, "development.gz": devpin, "sites.gz": keypin, "screen.gz": parpin}
    )
    for ct in counters.values():
        assert 2 * ct["requests"] == sum(ct.values())
    qualified = min(counters[k]["accepted"] for k in ("cmrc", "drcd")) >= 5000 and len(articles) >= 100
    write(
        REPORT,
        dict(
            bindings=bindings,
            corpus=corpus,
            files=files,
            admission=counters,
            training=meta,
            development=dict(
                **testmeta,
                articles=len(articles),
                paragraphs=len(paragraphs),
                earlier_supervision=overlaps,
            ),
            qualified=qualified,
            cost=receipt(cg, start),
        ),
    )
    print("enrolled", sha(REPORT), qualified)


def closed(pin):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Missing enrollment seal")
    doc = read(REPORT)
    assert doc["bindings"] == bind() and doc["qualified"]
    return doc


def rows(doc, name):
    if name not in {"training", "development"}:
        raise ValueError("Unknown split")
    return load_rows(LOCAL / (name + ".gz"), doc["files"][name + ".gz"])


def restore(doc, name):
    if (
        name not in {"training", "development"}
        or sha(LOCAL / (name + ".zip")) != doc["files"][name + ".zip"]
    ):
        raise ValueError("Changed printings")
    with ZipFile(LOCAL / (name + ".zip")) as z:
        bank = roster.restore(z)
    assert len(bank) == doc[name]["unique"]
    return bank


def view(item, bank, mode):
    """Return actual original cells, with no Unicode text supplied to the reader."""
    if mode not in {"original", "alternate", "erased"}:
        raise ValueError("Unknown paired view")
    q = Folio(tuple(bank[x - 1] for x in item["question"]))
    if mode == "erased":
        blank = paint.Glyph(33, 33, bytes((255,)) * 33 * 33 * 4)
        q = Folio((blank,) * len(q))
    p = Folio(tuple(bank[x - 1] for x in item["alternate" if mode == "alternate" else "original"]))
    return q, p


if __name__ == "__main__":
    prepare(*sys.argv[1:])
