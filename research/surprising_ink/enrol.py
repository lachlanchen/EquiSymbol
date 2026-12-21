"""Freeze the new questions and the publisher's complete ordered pairs, with text kept local."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from radial.stream_folio import png
from research.visible_subject import sources as old, study as prior, sentence_frames
from . import fetch, questions, study as s
from .study import c

ROOT = s.W / "enrol"


def earlier():
    m, h = prior.load("sources", s.PREVIOUS)
    a, j = prior.load("answers", s.PREVIOUS_ANSWERS)
    report = c.read(prior.path("result"), s.PREVIOUS_GRADE)
    check = c.read(prior.path("recount"), s.PREVIOUS_RECOUNT)
    if check["result"] != s.PREVIOUS_GRADE or a["source"] != s.PREVIOUS:
        raise ValueError("Unexpected previous evaluation")
    ref = list(
        c.consume(
            prior.FRAMES / "references.jsonl.gz", m["files"]["references.jsonl.gz"]
        )
    )
    ans = {
        x["id"]: x
        for x in c.consume(
            prior.ARCHIVE / "answers.jsonl.gz", a["files"]["answers.jsonl.gz"]
        )
    }
    assert set(ans) == {x["id"] for x in ref} and len(ans) == len(ref) == 1024
    totals = defaultdict(lambda: defaultdict(Counter))
    for x in ref:
        rec = ans[x["id"]]
        for k, p in rec["arms"].items():
            name = p["name"]
            key = (
                "right"
                if name == x["title"]
                else "blank"
                if not name
                else "in_other_position"
                if name in x["wording"]
                else "away"
            )
            totals[x["language"]][k][key] += 1
    for lang, arms in totals.items():
        for k, d in arms.items():
            assert sum(d.values()) == 512 and d["right"] == sum(
                report["strata"][subset][lang]["arms"][k]["name"]
                for subset in ("present", "missing")
            )
    return (
        h | j | c.pins([prior.path("result"), prior.path("recount")]),
        ref,
        dict(totals),
    )


def frames():
    new = [w for x in questions.EN + questions.ZH for w in x]
    held = {w for x in old.questions.EN + old.questions.ZH for w in x}
    training = {
        w
        for module in (old.frames, sentence_frames)
        for lang in ("en", "zh")
        for group in module.pools(lang)
        for w in group
    }
    if (
        len(new) != 64
        or len(set(new)) != 64
        or set(new) & (held | training)
        or any(q.count("@") != 1 for q in new)
    ):
        raise ValueError("Wording collision")
    return len(new)


def select(book, ref):
    _, past = old.existing()
    eligible, report = old.present(book, past + [x for x in ref if x["present"]])
    block = {x["title"] for x in past + ref}
    covered = set(old.m.titles(book))
    assert len(covered) == 12328
    # Earlier missing subjects are absent from this very same catalogue.
    assert not block & {r["title"] for r in eligible}
    need = sorted(
        (prior.rank("missing/" + v), v) for v in old.basic() if v not in block | covered
    )
    assert len(need) >= len(eligible)
    groups = []
    for left, (order, head) in zip(eligible, need[: len(eligible)], strict=True):
        assert head not in covered and left["title"] in covered
        groups.append(
            (left, dict(title=head, family=None, rank=order, rows=None, captioned=None))
        )
    return groups, report


def requests(groups, folder):
    refs = []
    source = []
    pictures = set()
    with ZipFile(folder / "questions.zip", "x") as z:
        for j, pair in enumerate(groups):
            g = j % 16
            for lang, words in [("en", questions.EN), ("zh", questions.ZH)]:
                for rev, word in enumerate(words[g]):
                    serif, damage = old.style(j, lang, rev)
                    for p, entry in enumerate(pair):
                        text = word.replace("@", entry["title"])
                        image = old.ink.snapshot(text, serif=serif, damage=damage)
                        old.spot_ink.sample(image)
                        raw = png(image)
                        rgb = old.ink.visual_hash(image)
                        sha = c.digest(raw)
                        if rgb in pictures:
                            raise ValueError("Repeated question pixels")
                        pictures.add(rgb)
                        z.writestr(ZipInfo(sha + ".png"), raw)
                        key = prior.rank("photo/" + sha)
                        source.append(dict(id=key, png=sha, rgb=rgb))
                        refs.append(
                            dict(
                                id=key,
                                ordinal=j,
                                present=not p,
                                form=g,
                                wording=text,
                                language=lang,
                                reverse=bool(rev),
                                serif=serif,
                                damage=damage,
                                **entry,
                            )
                        )
    source.sort(key=lambda v: v["id"])
    return {
        "source.jsonl.gz": c.rows(folder / "source.jsonl.gz", source),
        "references.jsonl.gz": c.rows(folder / "references.jsonl.gz", refs),
        "questions.zip": c.sha(folder / "questions.zip"),
    }


def pairs(data):
    for i, line in enumerate(data.decode("utf-8").splitlines()):
        src, target = line.strip().split("\t")
        a, b = src.split(), target.split()
        if not a or not b or any(len(k) != 1 for k in a + b):
            raise ValueError("Unrecognised publisher format")
        yield (i, "".join(a), "".join(b))


def lemon(folder):
    sources = []
    references = []
    stats = defaultdict(Counter)
    unique = set()
    for d in s.DOMAINS:
        raw = fetch.get("lemon_v2/" + d + ".txt")
        for i, x, y in pairs(raw):
            sha = c.digest(f"{d}/{i}/" + x)
            sources.append(dict(id=sha, source=x))
            references.append(dict(id=sha, target=y, index=i, domain=d))
            unique.add(x)
            stats[d]["n"] += 1
            stats[d]["short_source"] += int(len(s.norm(x)) < 8)
            stats[d]["different_lengths"] += int(len(x) != len(y))
            stats[d]["long"] += int(len(x) > s.MAXLEN)
            stats[d]["positions"] += len(x)
    assert len(sources) == len({z["id"] for z in sources}) and set(stats) == set(
        s.DOMAINS
    )
    # Hide domain and source position in the model input. Restore order by keyed join.
    sources.sort(key=lambda r: r["id"])
    hashes = {
        "reading.jsonl.gz": c.rows(folder / "reading.jsonl.gz", sources),
        "writing.jsonl.gz": c.rows(folder / "writing.jsonl.gz", references),
    }
    return hashes, dict(
        rows=len(references), unique=len(unique), malformed=0, domains=stats
    )


def main(lock):
    t = s.begin("enrol")
    if lock != s.EDITION or ROOT.exists():
        raise ValueError("Edition or local directory")
    q = frames()
    links, ref, diagnosis = earlier()
    bound = links | s.bindings(
        s.P / "enrol.py",
        s.P / "questions.py",
        prior.R / "sentence_frames.py",
        prior.R / "sources.py",
        Path("radial/stream_folio.py"),
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "records"
        folder.mkdir(mode=0o700)
        files, summary = lemon(folder)
        with old.v.library() as book:
            groups, report = select(book, ref)
            files.update(requests(groups, folder))
        c.verify(bound)
        s.check(files, folder)
        folder.rename(ROOT)
    s.finish(
        "enrol",
        t,
        bound,
        earlier=diagnosis,
        lemon=summary,
        transfer=dict(
            frames=q,
            pairs=len(groups),
            questions=8 * len(groups),
            census=report,
            qualified=len(groups) >= 64,
        ),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
