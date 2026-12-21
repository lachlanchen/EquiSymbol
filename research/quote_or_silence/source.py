"""Prospective inputs, previous exposure and the exact training schedules.

No model receives a publisher string for the proposed answer. Selection sees
the question polarity only for the matched speed panel and eligibility screen.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from equisymbol.quote_or_silence import DEEP, READER
from research.answer_transfer import printer
from research.evidence_geometry import reserve as history
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.visual_support import course as base, emit as previous
from research.visual_evidence import project, pictures, sources
from research.visual_reading.reserve import encode


OUT = Path("evidence/stream-v1/quote-or-silence")
PRIVATE = Path.home() / ".cache/equisymbol/quote-or-silence"
HERE = Path("research/quote_or_silence")
MODEL = Path("equisymbol/quote_or_silence.py")
PLAN = "c887cea4b10427cb2efb3f40f713f55515e23021ffe02dda5aef14a926a3c592"
PROOF = "4b1f8869e11ae35fa3b0e620bfeafe3b80b594affcd8d8c3cc2a26866ee89c3c"
COURSE = "ec536d6a1e0e1f75cf5962f110a54f780efc61fa05eba2a9dc04df20a1410126"
RECENT = "275cbdc204a8d3781330abffe454c7e1c8ec3c052e554a798a80abb58b350bcd"
SEED = 20270123
ARMS = ("all", "separated")
SIZES = (98304, 32768)
GROUPS = ("creative", "news", "reviews")
PIN = base.pin
ENGINE = base.codes
TAG = "quote-or-silence.v1"
INPUTS = ("schedule.npz", "transfer.gz", "references.gz", "panel.gz")


def admit(file, pin):
    PIN(file, pin)
    return read(file)


def digest(*args):
    return sources.digest(TAG, *args)


class Lines(printer.Typesetter):
    """Break where the author did. A newline has one address and zero ink."""

    def __init__(self):
        super().__init__("zh")

    def stamp(self, c):
        if c == "\n":
            return printer.Stamp(0.0, (0, 0), np.empty((0, 0), np.uint8))
        return super().stamp(c)

    def lines(self, s):
        parts = s.split("\n")
        for i, p in enumerate(parts):
            lines = list(super().lines(p)) or [""]
            if i + 1 < len(parts):
                lines[-1] += "\n"
            yield from lines


def seen():
    v = history
    pairs = [
        (v.first, v.old.PREVIOUS),
        (v.old, v.basis.PREVIOUS),
        (v.basis, v.prior.PREVIOUS),
        (v.prior, v.PREVIOUS),
        (v, RECENT),
    ]
    q, p = set(), set()
    for module, key in pairs:
        for r in module.inputs(key):
            if r["key"].startswith("zh"):
                p.add(sources.norm(r["passage"]))
                q.update(sources.norm(x) for x in r["questions"])
    return p, q


def preset():
    # A single private copy of each unmodified publisher edition.
    history.first.originals()
    published = history.editions()["zh-writing"]
    files = {"creative": history.PRIVATE / "sources" / published["file"]}
    PIN(files["creative"], published["sha256"])
    for k in GROUPS[1:]:
        files[k] = history.first.SOURCE / history.first.PINS["zh-" + k][0]
    return files


def editions():
    spec = admit(DEEP, READER)
    PIN(OUT / "protocol.md", PLAN)
    PIN(OUT / "proof.json", PROOF)
    assert int(spec["parameters"]) == 31165916
    for k in ("reader", "phrases"):
        item = spec["files"][k]
        PIN(DEEP.parent / item["path"], item["sha256"])
    earlier = base.read(base.BASE)
    assert spec["files"]["phrases"]["sha256"] == earlier["files"]["phrases"]["sha256"]
    return dict(
        plan=PLAN,
        proof=PROOF,
        model=READER,
        course=COURSE,
        dev=previous.ORIGINAL,
        prior=RECENT,
        editions={k: sha(p) for k, p in preset().items()},
        source=ENGINE(
            HERE / "source.py",
            MODEL,
            "research/evidence_geometry/reserve.py",
            "research/answer_transfer/printer.py",
            "research/visual_support/course.py",
            "research/visual_evidence/sources.py",
            "research/visual_evidence/project.py",
            "research/stream_held.py",
            "research/visual_evidence/emit.py",
            "research/visual_support/emit.py",
            "research/stream_exam_kit.py",
        ),
    )


def fingerprint(s):
    return sha256(sources.norm(s).encode()).digest()


def lesson_rows():
    prev = read(base.paths.POPULATION)
    literal = set()
    q, p = set(), set()
    for n, r in enumerate(
        load_rows(
            base.paths.COURSE / "rows.jsonl.gz", prev["private"]["rows.jsonl.gz"]
        ),
        1,
    ):
        literal.add(base.fingerprint(r["question"]))
        q.add(fingerprint(r["question"]))
        p.add(fingerprint(r["passage"]))
    assert n == 335002
    info = read(sources.OUT)
    status = []
    for arm in ("train", "calibration"):
        for r in project.rows(arm, info):
            question = r["question"]
            page = r["passage"]
            q.add(fingerprint(question))
            p.add(fingerprint(page))
            if arm == "train":
                status.append(
                    (
                        sources.LANG.index(r["language"]),
                        int(r["absent"]),
                        int(base.fingerprint(question) in literal),
                        len(question) + len(page),
                    )
                )
    labels = np.asarray(status, dtype=np.int32)
    assert labels.shape == (83148, 4)
    sizes = np.fromfile(project.BASE / "train/index", base.paths.INDEX)
    gold = np.fromfile(project.BASE / "train/sites", "<i4")
    assert np.array_equal(labels[:, 3], sizes["q"] + sizes["p"])
    assert np.array_equal(labels[:, 0], sizes["group"]) and np.array_equal(
        labels[:, 1], gold < 0
    )
    assert np.all(sizes["count"] == 1) and np.array_equal(
        sizes["address"], np.arange(len(gold))
    )
    return labels, q, p


def schedule(labels, arm, requests=SIZES):
    """Stratified cycles with length bucketing and whole-batch randomization."""
    assert arm in ARMS
    plan = []
    counts = {}
    groups, absent, repeated, lengths = labels.T
    rng = np.random.default_rng(SEED)
    for lang, total in enumerate(requests):
        assert total % 2 == 0
        for polarity in (0, 1):
            ids = np.flatnonzero(
                (groups == lang)
                & (absent == polarity)
                & ((arm == "all") | (repeated == 0))
            )
            if not len(ids):
                raise ValueError("Empty teaching cohort")
            n = total // 2
            selected = np.concatenate(
                [rng.permutation(ids) for _ in range(math.ceil(n / len(ids)))]
            )[:n]
            multiplicities = np.bincount(selected, minlength=len(labels))[ids]
            assert np.ptp(multiplicities) <= 1
            assert arm == "all" or not repeated[selected].any()
            counts[sources.LANG[lang] + ("_absent" if polarity else "_positive")] = (
                dict(
                    eligible=len(ids),
                    presentations=n,
                    distinct=len(np.unique(selected)),
                    prior=int(repeated[selected].sum()),
                    maximum=int(multiplicities.max()),
                )
            )
            plan.extend(selected)
    rows = rng.permutation(np.asarray(plan, dtype="<i4"))
    order = np.argsort(lengths[rows], kind="stable")
    # Keep a range of mark counts per minibatch and interleave natural topics.
    x = rows[order].reshape(-1, 32)
    rng.shuffle(x)
    return x, counts


def transfer(blocked_q, blocked_p):
    prior_p, prior_q = seen()
    font = Lines()
    data = []
    targets = []
    desc = {}
    for domain, filename in preset().items():
        count = Counter()
        for _, p, questions in history.original(filename):
            count["pages"] += 1
            count["original"] += len(questions)
            if fingerprint(p) in blocked_p or not font.supports(p):
                count[
                    "passage_excluded_overlap"
                    if fingerprint(p) in blocked_p
                    else "passage_unprintable"
                ] += len(questions)
                continue
            picture, layout = font.print(p)
            assert len(layout) == len(p) and "".join(font.lines(p)) == p
            raw = encode(picture, "clean")
            group = digest("transfer", p)
            kept = []
            for row in questions:
                query = row["question"]
                missing = not row["answers"]
                addresses = history.first.sites(p, row["answers"])
                if fingerprint(query) in blocked_q:
                    count["question_excluded_overlap"] += 1
                elif len(p) + len(query) > 960:
                    count["too_long"] += 1
                elif not font.supports(query):
                    count["unprintable_question"] += 1
                elif not missing and not addresses:
                    count["no_extractable_site"] += 1
                else:
                    key = digest("transfer", domain, row["id"], p, query)
                    prior = sources.norm(query) in prior_q
                    true_p = sources.norm(p) in prior_p
                    kept.append((key, missing))
                    count["kept"] += 1
                    count["absent" if missing else "answerable"] += 1
                    count["prior_question"] += int(prior)
                    count["prior_passage"] += int(true_p)
                    data.append(
                        dict(
                            id=key,
                            group=group,
                            language="zh",
                            domain=domain,
                            passage=p,
                            question=query,
                            pixels=sha256(raw).hexdigest(),
                        )
                    )
                    targets.append(
                        dict(
                            id=key,
                            group=group,
                            domain=domain,
                            absent=missing,
                            sites=addresses,
                            prior_question=prior,
                            prior_passage=true_p,
                            publisher=row["id"],
                        )
                    )
            count["eligible_pages"] += int(bool(kept))
            count["printed_with_lf"] += int(bool(kept) and "\n" in p)
            count["paired_pages"] += int(len(set(k for _, k in kept)) == 2)
        assert count["original"] == 1500
        assert (
            sum(
                count[k]
                for k in (
                    "too_long",
                    "no_extractable_site",
                    "passage_unprintable",
                    "question_excluded_overlap",
                    "unprintable_question",
                    "passage_excluded_overlap",
                    "kept",
                )
            )
            == 1500
        )
        desc[domain] = dict(count)
    assert len({r["id"] for r in data}) == len(targets) > 0
    return data, targets, desc


def quota(by, domains, n=64):
    used = set()
    chosen = []
    for j, k in enumerate(domains):
        i = 0
        for row in sorted(by[k]):
            if i >= n // len(domains) + int(j < n % len(domains)):
                break
            if row[1] not in used:
                used.add(row[1])
                chosen.append(row)
                i += 1
    for k in domains:
        for row in sorted(by[k]):
            if len(chosen) == n:
                return chosen
            if row[1] not in used:
                used.add(row[1])
                chosen.append(row)
    return chosen


def select(cases):
    # No target wording enters this comparison manifest.
    pool = defaultdict(lambda: [[], []])
    for domain, passage, key, absent in cases:
        pool[domain, passage][int(absent)].append((digest("item", key), key))
    paired = defaultdict(list)
    for (k, group), (pos, neg) in pool.items():
        if pos and neg:
            paired[k].append(
                (digest("paragraph", group), group, k, min(pos)[1], min(neg)[1])
            )
    result = []
    for lang, domains in (("en", ("squad",)), ("zh", GROUPS)):
        for rank, gg, k, p, n in quota(paired, domains):
            for key in sorted((p, n), key=lambda i: digest("request", i)):
                result.append(dict(id=key, domain=k, language=lang, page=gg, rank=rank))
    result.sort(key=lambda r: digest("mix", r["id"]))
    assert len({r["id"] for r in result}) == len(result) > 0
    return result


def panel(X, Y):
    info = read(sources.OUT)
    cases = []
    gold = load_rows(
        sources.PRIVATE / "dev.labels.gz", info["private"]["dev.labels.gz"]
    )
    for x, y in zip(pictures.inputs(info), gold, strict=True):
        assert x["id"] == y["id"]
        if x["language"] == "en":
            cases.append(
                ("squad", pictures.rawsha(x["passage"].encode()), x["id"], y["absent"])
            )
    for x, y in zip(X, Y, strict=True):
        assert x["id"] == y["id"]
        cases.append(
            (x["domain"], pictures.rawsha(x["passage"].encode()), x["id"], y["absent"])
        )
    return select(cases)


def verify(key, targets=False):
    desc = admit(OUT / "source.json", key)
    assert desc["bindings"] == editions()
    for name in INPUTS:
        if name != "references.gz" or targets:
            PIN(PRIVATE / name, desc["files"][name])
    return desc


def main(plan, proof):
    start = perf_counter()
    root = bounds(8, False)
    assert (plan, proof) == (PLAN, PROOF)
    auth = editions()
    if (
        any((PRIVATE / name).exists() for name in INPUTS)
        or (OUT / "source.json").exists()
    ):
        raise FileExistsError("Sealed cohort")
    base.dataset(COURSE)
    previous.sources()
    labels, q, p = lesson_rows()
    batches = {}
    counts = {}
    for arm in ARMS:
        batches[arm], counts[arm] = schedule(labels, arm)
        assert batches[arm].shape == (4096, 32)
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (PRIVATE / "schedule.npz").open("xb") as f:
        np.savez(f, **batches)
    X, Y, stats = transfer(q, p)
    study = panel(X, Y)
    files = {"schedule.npz": sha(PRIVATE / "schedule.npz")}
    for name, data in zip(INPUTS[1:], (X, Y, study), strict=True):
        files[name] = save_rows(PRIVATE / name, data)
    assert auth == editions()
    cost = receipt(root, start)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    data = dict(
        bindings=auth,
        files=files,
        schedule=counts,
        pages=stats,
        selection=dict(
            questions=len(study), by_domain=dict(Counter(x["domain"] for x in study))
        ),
        cost=cost,
    )
    write(OUT / "source.json", data)
    print(data["pages"], data["selection"], sha(OUT / "source.json"), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
