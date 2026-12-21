"""Prepare authentic questions, role reversals and original prints. No model."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from equisymbol.visual_dialogue import ink
from research.visible_subject import questions, companions
from radial.stream_folio import png
from . import study as s, test_frames, paper, qualify, collect
from .study import c, old

FRAMES = s.W / "conditions"


def original():
    source = c.read(old.path("sources"), s.PINS[str(old.path("sources"))])
    fitted = c.read(old.path("fit"), s.PINS[str(old.path("fit"))])
    fields = source["files"]
    refs = list(
        c.consume(old.FRAMES / "references.jsonl.gz", fields["references.jsonl.gz"])
    )
    addresses = {
        r["id"]: r["png"]
        for r in c.consume(old.FRAMES / "source.jsonl.gz", fields["source.jsonl.gz"])
    }
    assert len(addresses) == len(refs) == len({r["id"] for r in refs})
    for r in refs:
        r["png"] = addresses[r["id"]]
    absent = set(c.read(old.FRAMES / "excluded.json", fields["excluded.json"]))
    comp = c.read(old.path("companions"), fitted["companion"])
    oldtrain = list(
        c.consume(
            companions.FOLDER / companions.LABELS, comp["files"][companions.LABELS]
        )
    )
    assert len(oldtrain) == old.N
    return (
        refs,
        absent,
        c.check(old.FRAMES / "requests.zip", fields["requests.zip"]),
        oldtrain,
    )


def reads():
    record = c.read(s.A / "qualification.json", s.PINS[str(s.A / "qualification.json")])
    assert record["checker"] == c.sha(s.R / "qualify.py")
    rows = c.read(s.W / "review.json", record["review"])
    assert rows == qualify.prepare()
    retained = [v for v in rows if v["at"] is not None]
    assert qualify.counts(rows) == record["groups"]["all"]
    return retained


def freeze(folder):
    refs, exclude, photos, prior = original()
    kept = reads()
    protected = set(exclude) | {v["target"] for v in kept}
    prompts = set()
    template = set()
    labels = []
    pictures = {}

    def store(image, line, at, xy, target, face, damage, **meta):
        raw = png(image)
        name = c.digest(raw)
        doc = dict(rgb=ink.visual_hash(image), png=name, id=s.key(name))
        if name not in pictures:
            storage.writestr(ZipInfo(name + ".png"), raw)
            pictures[name] = doc
        else:
            assert pictures[name] == doc
        labels.append(
            dict(
                text=line,
                title=line[at[target]],
                centres=xy,
                positions=list(at),
                target=target,
                serif=face,
                damage=damage,
                **doc,
                **meta,
            )
        )
        prompts.add(c.identity(line))
        if len(at) == 1:
            template.add(c.identity(line[: at[0]] + "@" + line[at[0] + 1 :]))

    census = defaultdict(Counter)
    types = defaultdict(set)
    pairs = defaultdict(dict)
    with ZipFile(folder / "requests.zip", "x") as storage:
        for item in kept:
            src = item["src"]
            line = item["text"]
            i = item["at"]
            assert line[i] == item["target"]
            prompts.add(c.identity(line))
            template.add(c.identity(line[:i] + "@" + line[i + 1 :]))
            images = []
            for face in (False, True):
                damage = (
                    1 + int(s.key("damage/" + item["rank"])[:12], 16) % 31
                    if face
                    else 0
                )
                try:
                    im, xy = paper.render(line, [i], face, damage)
                except ValueError as exc:
                    reason = "font" if not ink.supported(line, face) else "layout"
                    print("unsupported", src, reason, type(exc).__name__, flush=True)
                    census[src][reason] += 1
                    break
                images.append((im, xy, face, damage))
            if len(images) < 2:
                continue
            types[src].add(line[i])
            census[src]["kept"] += 1
            first = next(collect.HAN.finditer(line)).start()
            assert first <= i
            census[src]["nonfirst"] += int(i > first)
            census[src]["multi"] += int(item["han"] > 1)
            for im, xy, face, damage in images:
                store(
                    im,
                    line,
                    [i],
                    xy,
                    0,
                    face,
                    damage,
                    part="natural",
                    group=item["i"],
                    source=src,
                    kind=item["kind"],
                    nonfirst=i > first,
                    multi=item["han"] > 1,
                )
        assert (
            all(len(v) >= 16 for v in types.values())
            and len(set.union(*types.values())) >= 32
        )
        with ZipFile(photos) as z:
            assert len(refs) == len(z.namelist()) == 1024
            for e in refs:
                j, ok, lang, rev = (
                    e["ordinal"],
                    e["present"],
                    e["language"],
                    e["reverse"],
                )
                line = e["wording"]
                frame = (questions.EN if lang == "en" else questions.ZH)[e["form"]][
                    int(rev)
                ]
                q, at = paper.fill(frame, [e["title"]])
                assert line == q
                image, xy = paper.render(q, at, e["serif"], e["damage"])
                assert png(image) == z.read(e["png"] + ".png")
                assert c.digest(png(image)) == e["png"] and e["title"] in exclude
                assert pairs[j].setdefault(ok, e["title"]) == e["title"]
                store(
                    image,
                    line,
                    at,
                    xy,
                    0,
                    e["serif"],
                    e["damage"],
                    part="retain",
                    group=j,
                    lang=lang,
                    present=ok,
                    reverse=rev,
                )
        assert len(pairs) == 128
        for j, m in sorted(pairs.items()):
            for lang, frames in (("en", test_frames.EN), ("zh", test_frames.ZH)):
                value = int(s.key(f"style/{j}/{lang}")[:12], 16)
                face = bool(value % 2)
                damage = 1 + (value // 2) % 31
                k = j % len(frames)
                assert len(frames) == 16 and len(set(frames[k])) == 2
                for req, frame in enumerate(frames[k]):
                    template.add(c.identity(frame))
                    for swap in (False, True):
                        glyphs = (m[not swap], m[swap])
                        line, at = paper.fill(frame, glyphs)
                        im, xy = paper.render(line, at, face, damage)
                        store(
                            im,
                            line,
                            at,
                            xy,
                            req,
                            face,
                            damage,
                            part="cross",
                            group=j,
                            lang=lang,
                            swap=swap,
                            present=glyphs[req] == m[True],
                            frame=k,
                        )
    new = {r["title"] for r in labels if r["part"] == "natural"}
    if len(pictures) != len(labels):
        # All references survive. Read an exactly identical page only once.
        print("identical pages", len(labels) - len(pictures))
    raw = sorted(pictures.values(), key=lambda x: x["id"])
    assert len(raw) == len(set(x["id"] for x in raw))
    train = {x for v in prior for x in v["subjects"]}
    texts = {
        c.identity(v["frame"].replace("@", x)) for v in prior for x in v["subjects"]
    }
    known = {h for v in prior for h in v["rgb"]}
    actual = {v["rgb"] for v in labels if v["part"] == "natural"}
    held = {c.identity(v["text"]) for v in labels if v["part"] == "natural"}
    signed = {
        "references.jsonl.gz": c.rows(folder / "references.jsonl.gz", labels),
        "input.jsonl.gz": c.rows(folder / "input.jsonl.gz", raw),
        "exclude.json": c.save(
            folder / "exclude.json",
            dict(
                names=sorted(protected),
                templates=sorted(template),
                questions=sorted(prompts),
                rgb=sorted(v["rgb"] for v in raw),
            ),
        ),
        "requests.zip": c.sha(folder / "requests.zip"),
    }
    return dict(
        files=signed,
        pictures=len(raw),
        rows=len(labels),
        rejected=len(kept)
        - sum(
            len(
                [
                    1
                    for r in labels
                    if r["part"] == "natural" and r["source"] == n and not r["serif"]
                ]
            )
            for n in collect.RUNS
        ),
        by_panel=dict(Counter(r["part"] for r in labels)),
        counts={k: dict(v, subjects=len(types[k])) for k, v in census.items()},
        natural_types=len(new),
        prior_fit=dict(
            natural_types=len(new & train),
            natural_lines=len(held & texts),
            natural_rasters=len(actual & known),
        ),
        natural_vs_repeated=len(
            new & {r["title"] for r in labels if r["part"] == "retain"}
        ),
    )


def main(release):
    t = s.begin("source")
    assert release == s.PINS[str(s.A / "qualification.json")]
    bound = s.bind(
        Path(__file__).relative_to(Path.cwd()),
        s.R / "test_frames.py",
        s.R / "paper.py",
        s.R / "qualify.py",
        old.R / "questions.py",
        old.R / "companions.py",
        old.path("companions"),
    )
    if FRAMES.exists():
        raise FileExistsError(FRAMES)
    with TemporaryDirectory(dir=s.W) as tmp:
        meta = freeze(Path(tmp))
        assert meta["by_panel"]["cross"] == meta["by_panel"]["retain"] == 1024
        Path(tmp).rename(FRAMES)
    s.publish("source", t, bound, **meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
