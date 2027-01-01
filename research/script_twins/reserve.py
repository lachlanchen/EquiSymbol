"""Reserve questions from DRCD development behind the unchanged ILM exposure guard."""

from collections import Counter, defaultdict
from itertools import combinations
import importlib.util
from pathlib import Path
import sys

from research.open_reading import corpus as d, reserve as ro
from . import study as s, inventory
from .study import old, c

ROOT = Path("../ImagizedLanguageModel")
GUARD = ROOT / "scripts/span_reservation.py"
GUARD_PIN = "f5d54721c11c3529d59e63ec39f05d0523d0de094d9a24562e68cb7d55a7ae9c"
DEV = "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928"
FORMS = "alignment.json"


def rank(*parts):
    return c.digest("/".join([str(s.SEED), *map(str, parts)]))


def guard():
    path = c.check(GUARD, GUARD_PIN)
    spec = importlib.util.spec_from_file_location("ilm_span_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def views(text, project):
    return {d.signature(text), d.signature(project(text))}


def screen(project):
    titles = set()
    prompts = set()

    def corpus():
        for lang in ("zh", "en"):
            for _, title, p, questions in d.pages(lang):
                if lang == "zh":
                    titles.update(views(title, project))
                    yield from sorted(views(p, project))
                else:
                    titles.add(title)
                    yield d.signature(p)
                for q in questions:
                    text = d.clean(q["question"])
                    both = views(text, project) if lang == "zh" else {d.signature(text)}
                    prompts.update(both)
                    yield from sorted(both)

    events = d.Overlap(corpus())
    return titles, prompts, events


def candidates(allowed, source, project, train, support):
    titles, prompts, overlap = train
    out = defaultdict(list)
    counts = Counter()
    for a in source:
        name = a["title"].replace("_", " ")
        group = d.signature(project(name))
        blocked = not group or not titles.isdisjoint(views(name, project))
        for p in a["paragraphs"]:
            counts["paragraphs"] += 1
            uid = str(p["id"])
            if uid not in allowed:
                counts["guarded_out"] += 1
                continue
            if blocked:
                counts["training_title"] += 1
                continue
            body = d.clean(p["context"])
            if not body or len(body) >= d.CAP or not set(body) <= support:
                counts["length_or_display"] += 1
                continue
            both = views(body, project)
            if any(overlap.matches(x) for x in both):
                counts["training_run"] += 1
                continue
            choices = []
            for q in p["qas"]:
                rec = d.decode(body, q, "zh")
                if (
                    not d.usable(rec)
                    or len(rec["q"]) + len(body) > d.CAP
                    or not set(rec["q"]) <= support
                ):
                    counts["ineligible_question"] += 1
                    continue
                forms = views(rec["q"], project)
                if not prompts.isdisjoint(forms) or any(
                    overlap.matches(x) for x in forms
                ):
                    counts["training_question"] += 1
                    continue
                choices.append(rec)
            choices.sort(key=lambda q: rank("question", uid, q["id"]))
            pair = next(
                (
                    (x, y)
                    for x, y in combinations(choices, 2)
                    if d.disjoint(x, y, "zh")
                    and views(x["q"], project).isdisjoint(views(y["q"], project))
                ),
                None,
            )
            if pair is None:
                counts["no_pair"] += 1
                continue
            counts["eligible"] += 1
            out[c.digest(group)].append(
                dict(
                    pid=uid,
                    lang="zh",
                    group=c.digest(group),
                    donor=None,
                    passage=body,
                    questions=pair,
                )
            )
    counts["eligible_titles"] = len(out)
    selected = []
    papers = set()
    questions = set()
    for group in sorted(out, key=lambda n: rank("title", n)):
        for row in sorted(out[group], key=lambda a: rank("page", a["pid"])):
            text = views(row["passage"], project)
            words = {v for r in row["questions"] for v in views(r["q"], project)}
            if not papers.isdisjoint(text) or not questions.isdisjoint(words):
                counts["duplicate"] += 1
                continue
            papers.update(text)
            questions.update(words)
            selected.append(row)
            break
        if len(selected) == 128:
            break
    counts["retained"] = len(selected)
    assert len({row["group"] for row in selected}) == len(selected)
    return counts, selected


def main(plan, primary):
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        s.R / "inventory.py",
        old.R / "reserve.py",
        old.R / "corpus.py",
        *inventory.FILES,
        c.check(GUARD, GUARD_PIN),
        ro.FACES["zh"][0],
        c.check(old.path("reservation"), primary),
    )
    assert plan == s.PLAN
    base = old.read("reservation", primary)
    assert base["files"][ro.GRID] == inventory.BASIC
    forms = inventory.build()
    bank = inventory.lexicon()
    marks = bank.alphabet.spelling
    support = d.font_chars(*ro.FACES["zh"]) & {
        v for v in marks.tiles.table if v and bank.known(marks.cell(v)) == v
    }
    gate = guard()
    source = c.read(gate.development_path(), DEV)["data"]
    # Use only the membership boundary of the original reservation.
    allowed = {str(p["id"]) for p in gate.reservation().filter_development(source)}
    print("development", len(source), "cleared paragraphs", len(allowed), flush=True)
    train = screen(gate.normalized)
    counts, selected = candidates(allowed, source, gate.normalized, train, support)
    print("chosen", counts, flush=True)
    if not selected:
        raise ValueError("No eligible material")
    manifest, targets, observed = [], [], []
    files = {
        ro.PAGES: c.install(
            s.W / ro.PAGES,
            lambda f: ro.render(selected, f, manifest, targets, observed),
        )
    }
    files[ro.PANEL] = c.rows(s.W / ro.PANEL, observed)
    files[ro.REFERENCES] = c.rows(s.W / ro.REFERENCES, targets)
    files[FORMS] = c.save(s.W / FORMS, dict(aliases=forms.aliases, new=forms.new))
    assert len({x["page_png"] for x in manifest}) == len(selected)
    assert len({q["id"] for x in manifest for q in x["questions"]}) == 2 * len(selected)
    s.finish(
        "reservation",
        t,
        b,
        files=files,
        counts=counts,
        eligible_after_guard=len(allowed),
        cases=manifest,
        primary=primary,
        aliases=len(forms.aliases),
        new=len(forms.new),
        classes=len(forms.codes),
        supplementary_shapes=len(support),
        sources=dict(
            train={k: v["train"][1] for k, v in d.FILES.items()},
            drcd_dev=DEV,
            ts=inventory.TS,
            st=inventory.ST,
            original_grid=inventory.BASIC,
        ),
        guard=GUARD_PIN,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
