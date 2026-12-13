"""Lock every new physical question after the two independent release chains close."""

from __future__ import annotations
from collections import defaultdict, Counter
from contextlib import contextmanager
import sys
import time

from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import lexicon
from radial.stream_neighbor import ACTIONS, MAXIMUM
from research import check_stream_manuscript_results as verification
from research import grade_stream_manuscripts as detector
from research import train_stream_neighbor as fit
from research import stream_neighbor_sources as source
from research import stream_neighbor_questions as phrasing
from research import emit_stream_visual_match as table_model
from research.stream_neighbor_sources import PUB, ROOT, material, read, write, sha, cpu, receipt
from research.stream_exam_kit import save_rows, load_rows

SEAL = PUB / "questions.json"
PRIVATE = ROOT / "panel"
BANK = PRIVATE / "pixels.bin"
INDEX = PRIVATE / "descriptions.jsonl.gz"
PAGES = PRIVATE / "albums.jsonl.gz"
QUESTIONS = PRIVATE / "questions.jsonl.gz"
KEY = PRIVATE / "references.jsonl.gz"
TABLES = PRIVATE / "tables.jsonl.gz"
MODES = ("page", "table")
STYLES = ("reference", "automatic")
TESTS = ("alternate", "identical")
ROLES = ("before", "same", "after")
CHANGES = ("second", "shift", "rotate", "exact")


def require(detector_pin, router, baseline, experiment):
    if not __debug__ or not detector_pin or sha(verification.VERIFY) != detector_pin:
        raise ValueError("Need a fully reviewed page release")
    check = read(verification.VERIFY)
    assert sha(verification.__file__) == check["program"] and check["totals"]["outputs"] == 800
    meta, rows, archive = detector.replay(check["result"])
    pack, records = detector.verified(meta["predictions"])
    assert archive == pack
    one = fit.attest("continue", baseline)
    two = fit.attest("displace", experiment)
    assert one["router"] == two["router"] == router and one["data"] == two["data"]
    fit.route.attest(router)
    assert sha(source.PUB / "plan.md") == fit.corpus.PLAN
    return (
        dict(
            detector=detector_pin,
            router=router,
            control=baseline,
            candidate=experiment,
            reader=fit.CONTROL,
            plan=fit.corpus.PLAN,
            code=sha(__file__),
            comparison=sha(table_model.__file__),
        ),
        rows,
        records,
    )


class Archive:
    def __init__(self, stream):
        self.index = {}
        self.info = []
        self.stream = stream

    def add(self, cell):
        key = cell.digest
        if key not in self.index:
            self.index[key] = len(self.info)
            self.info.append(dict(shape=[cell.width, cell.height], sha=key, offset=self.stream.tell()))
            self.stream.write(cell.rgba)
        return self.index[key]


@contextmanager
def pictures():
    info = list(load_rows(INDEX, sha(INDEX)))
    with BANK.open("rb") as stream:

        def get(j):
            if not 0 <= j < len(info):
                raise IndexError("Bad image address")
            r = info[j]
            w, h = r["shape"]
            stream.seek(r["offset"])
            g = Glyph(w, h, stream.read(4 * w * h))
            assert g.digest == r["sha"]
            return g

        yield get


def manifest_rows(grades, reported, recorder):
    spec = material.certify(source.INVENTORY)
    references = iter(grades)
    predictions = iter(reported)
    pending = iter(material.examples(source.INVENTORY, "test"))
    for m, r in zip(spec["assignment"], material.rows(["chars"]), strict=True):
        if m["split"] != "test" or m["original"] != m["row"]:
            continue
        v, blob, _ = next(pending)
        mark = next(references)
        pred = next(predictions)
        assert m == v and mark["split"] == "test" and pred["input"] == mark["input"]
        assert mark["input"]["source"] == m["source"] and mark["group"] == m["group"]
        img = material.open_page(blob)
        p = source.package(m, img, r["chars"])
        refs = []
        for y in p["cells"]:
            g = Glyph.from_image(img.crop(y["box"]))
            assert g.digest == y["sha"]
            refs.append(recorder.add(g))
        system = pred["results"]["adapted"]
        layout = mark["answers"]["adapted"]
        candidates = [Glyph.from_image(img.crop(b["rect"])) for b in system["marks"]]
        assert Folio(tuple(candidates)).fingerprint == system["surface"]
        bank = [recorder.add(g) for g in candidates]
        p.update(
            reference=refs, automatic=bank, relation=layout["chain"], automatic_hash=system["surface"]
        )
        yield p
    assert not list(pending)


def assemble(pages):
    groups = defaultdict(list)
    table = []
    omissions = Counter()
    where = {p["id"]: p for p in pages}
    for p in pages:
        for j, q in enumerate(p["pairs"]):
            groups[p["group"]].append((p["id"], j))
    for items in groups.values():
        picked = []
        used = set()
        keys = set()
        values = set()
        for n, i in items:
            p = where[n]
            q = p["pairs"][i]
            j = q["pos"]
            parent, k = q["donor"]
            trio = (p["reference"][j], where[parent]["reference"][k], p["reference"][j + 1])
            a = p["cells"][j]["raw"]
            b = p["cells"][j + 1]["raw"]
            if used.intersection(trio) or len(set(trio)) != 3:
                omissions["pixels"] += 1
            elif a in keys or a in values or b in keys or a == b:
                omissions["labels"] += 1
            else:
                used.update(trio)
                keys.add(a)
                values.add(b)
                picked.append(dict(source=n, pair=i, signs=list(trio)))
            if len(picked) == 8:
                table.append(picked)
                picked = []
                used.clear()
                keys.clear()
                values.clear()
        omissions["leftover"] += len(picked)
    assert sum(omissions.values()) + 8 * len(table) == sum(map(len, groups.values()))
    return table, dict(omissions)


def table_items(tables, lookup):
    for i, table in enumerate(tables):
        triples = [r["signs"] for r in table]
        for k, entry in enumerate(table):
            for phase, kind in enumerate(CHANGES):
                changed = kind == "shift"
                rows = [[r[0], triples[j - int(changed)][2]] for j, r in enumerate(triples)]
                if kind == "rotate":
                    rows = rows[5:] + rows[:5]
                raw = dict(
                    id=32 * i + 4 * k + phase,
                    pairs=rows,
                    query=entry["signs"][0 if kind == "exact" else 1],
                    language=k % 2,
                    variant=(8 * i + k) % 6,
                )
                msg = table_model.compose(raw)
                b = msg.bind(lookup)
                assert len(b.positions) == 17
                target = triples[k - int(changed)][2]
                yield (
                    b,
                    dict(
                        table=i, row=k, phase=kind, source=entry["source"], target=target, language=k % 2
                    ),
                )


def label_info(char, alphabet):
    literal = char["raw"]
    return dict(
        unlisted=len(literal) == 1 and literal not in alphabet,
        supplementary=len(literal) == 1 and ord(literal) > 65535,
        opaque=len(literal) != 1,
        uncertain=char["scalar"] is None,
    )


def page_items(pages, lookup, alphabet):
    seq = 0
    where = {p["id"]: p for p in pages}
    for page in pages:
        chain = dict(page["relation"])
        for choice in page["pairs"]:
            index = choice["pos"]
            section = choice["donor"]
            image = where[section[0]]["reference"][section[1]]
            lang = seq % 2
            form = (seq // 2) % 2
            for layer in STYLES:
                photos = page[layer]
                centers = chain if layer == "automatic" else {j: j for j in range(len(photos))}
                focus = centers.get(index)
                for cue in TESTS:
                    actual = image if cue == "alternate" else (None if focus is None else photos[focus])
                    for j, role in enumerate(ROLES):
                        goal = centers.get(index + j - 1)
                        b = None
                        status = "available"
                        if not photos:
                            status = "empty"
                        elif actual is None:
                            status = "missing_repeat"
                        else:
                            user = phrasing.line(actual, lang, form, j, test=True)
                            n = len(photos) + 6 + len(user.words(lookup, {actual: 0}))
                            if n + ACTIONS - 1 > MAXIMUM:
                                status = "oversize"
                            else:
                                b = phrasing.sample(lookup, photos, actual, lang, form, j, test=True)
                                assert len(b.prompt) == n and not b.target
                        target = photos[goal] if goal is not None else None
                        yield (
                            b,
                            dict(
                                source=page["id"],
                                group=page["group"],
                                pair=seq,
                                language=lang,
                                form=form,
                                layer=layer,
                                cue=cue,
                                role=role,
                                position=index,
                                disjoint=not choice["query_seen"] and not choice["key_seen"],
                                query=image,
                                provided=actual,
                                focus=focus,
                                target=target,
                                goal=goal,
                                status=status,
                                key_oov=choice["outside"],
                                key_high=choice["supplementary"],
                                **label_info(page["cells"][index + j - 1], alphabet),
                            ),
                        )
            seq += 1


def verify(pin):
    if not __debug__ or not pin or sha(SEAL) != pin:
        raise ValueError("A signed neighbor panel is required")
    r = read(SEAL)
    cfg = r["bindings"]
    assert require(cfg["detector"], cfg["router"], cfg["control"], cfg["candidate"])[0] == cfg
    assert all(sha(f) == r["private"][f.name] for f in (INDEX, BANK, PAGES, QUESTIONS, KEY, TABLES))
    return r


def main(detector_pin, router, baseline, experiment):
    c = cpu()
    start = time.perf_counter()
    bindings, rows, reported = require(detector_pin, router, baseline, experiment)
    assert not SEAL.exists()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    seen = {
        c["sha"] for p in source.load(fit.corpus.ENROLLMENT) if p["split"] == "train" for c in p["cells"]
    }
    alphabet = source.verified()
    with BANK.open("xb") as file:
        archive = Archive(file)
        pages = list(manifest_rows(rows, reported, archive))
    assert len(pages) == 112 and sum(len(p["cells"]) for p in pages) == 22032
    summary = source.choose(pages, alphabet, 8, seen)
    eligible = summary["selected"] >= 64 and summary["groups"] >= 3
    tables, missing = assemble(pages)
    codec, joint = fit.corpus.language()
    lookup = lexicon(codec)
    questions = []
    answers = []
    for mode, seq in (
        ("page", page_items(pages, lookup, alphabet)),
        ("table", table_items(tables, lookup)),
    ):
        for b, details in seq:
            ident = len(questions)
            prompt = None if b is None else dict(prompt=list(b.prompt), bank=list(b.objects))
            questions.append(dict(id=ident, mode=mode, observation=prompt))
            answers.append(dict(id=ident, mode=mode, **details))
    counts = Counter(a.get("status", "table") for a in answers)
    assert len(questions) == summary["selected"] * 12 + len(tables) * 32
    for f, z in [
        (INDEX, archive.info),
        (PAGES, pages),
        (TABLES, tables),
        (QUESTIONS, questions),
        (KEY, answers),
    ]:
        save_rows(f, z)
    with pictures() as get:
        for i in range(len(archive.info)):
            assert joint.known(get(i)) is None
    print("photos", len(archive.info), summary, "tables", len(tables), missing, counts, flush=True)
    assert time.perf_counter() - start < 3600
    write(
        SEAL,
        dict(
            bindings=bindings,
            private={f.name: sha(f) for f in (INDEX, BANK, PAGES, TABLES, QUESTIONS, KEY)},
            enrollment=summary,
            eligible=eligible,
            photos=len(archive.info),
            tables=len(tables),
            losses=missing,
            counts=counts,
            queries=len(questions),
            resources=receipt(c, start),
        ),
    )
    verify(sha(SEAL))
    print(sha(SEAL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
