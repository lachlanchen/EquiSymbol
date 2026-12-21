"""Paired question experiments use the two complete original editions."""

from io import BytesIO
from pathlib import Path
import os
from zipfile import ZipFile
from research.surprising_ink import study as prior, transfer as t, readback as back
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import atlas_book, ink

A = c.BASE / "read-history"
P = Path("research/read_history")
W = Path.home() / ".cache/equisymbol/read-history"
M = c.M
REG = "0a5c333be1953fcd83f2e52b5762141e3df9da1abdff574fda4f9a55f0333129"
FRAMES = "3d23ccb65937c95c58eb20e14078f3ee77580c078a39b35adeaa3797f843a5da"
READ = "58812ab2cec178f11fa26b4c6fd25b97b74b230274cb04bac619dee9d52dbb96"
METHODS = ("local", "single", "cross")
SAMPLES = {"previous": 976, "commons": 128}


def bindings(*extra):
    return {
        str(A / "protocol.md"): REG,
        str(A / "prompts.json"): FRAMES,
        "docs/forms.html": atlas_book.PIN,
        str(prior.path("readings")): READ,
    } | c.pins(
        [
            P / "study.py",
            P / "__init__.py",
            "research/visual_dialogue/common.py",
            M / "ink.py",
            M / "atlas_book.py",
            M / "history_reader.py",
            "equisymbol/read_history.py",
            "equisymbol/gap_release.py",
            "equisymbol/illustrated_release.py",
            "equisymbol/read_gap.py",
            "equisymbol/read_illustrated.py",
            "equisymbol/sightline_model.py",
            *extra,
        ]
    )


def start(tag, gpu=False):
    os.umask(0o077)
    now = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(now)["memory.max"]) > 8 << 30
    ):
        raise ValueError("One CPU process")
    if (A / (tag + ".json")).exists():
        raise FileExistsError(tag)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise ValueError("Private folder required")
    c.verify(bindings())
    return now


def finish(tag, now, b, **kwargs):
    b = b | bindings(P / (tag + ".py"))
    c.verify(b)
    record = dict(stage=tag, bindings=b, cost=c.cost(now), **kwargs)
    print(
        tag,
        c.save(A / (tag + ".json"), record),
        round(record["cost"]["wall_s"], 2),
        flush=True,
    )


def load(tag, pin):
    assert pin
    path = A / (tag + ".json")
    x = c.read(path, pin)
    b = x["bindings"]
    assert x["stage"] == tag and bindings(P / (tag + ".py")).items() <= b.items()
    c.verify(b)
    if "files" in x:
        prior.check(x["files"], W)
    return x, b | {str(path): pin}


def preceding():
    check, b = prior.load("readings", READ)
    run, hs = prior.load("transfer", check["transfer"])
    prior.check(run["files"], t.FOLDER)
    d, _, prev, info, _ = t.studies(run["recount"])
    assert d.items() <= hs.items() and hs.items() <= b.items()
    group, cases, archive = next(
        row for row in t.panels(prev, info) if row[0] == "fresh"
    )
    assert len(cases) == SAMPLES["previous"]
    return b | bindings(), run, info, cases, archive


def png(pic):
    f = BytesIO()
    pic.save(f, "PNG")
    return f.getvalue()


def public(book):
    prompts = c.read(A / "prompts.json", FRAMES)

    def key(z):
        return c.digest(("history/v1/" + z).encode())

    names = sorted(
        (
            x
            for x, q in book.entries.items()
            if x not in "水日" and "\u4e00" <= x <= "\u9fff" and len(q.pictures) >= 3
        ),
        key=key,
    )
    assert len(names) >= 32
    for i, x in enumerate(names[:32]):
        family = book.lookup(x).group
        for lang in ("en", "zh"):
            for j, prompt in enumerate(prompts[lang][i % 8]):
                assert prompt.count("@") == 1
                phrasing = prompt.replace("@", x)
                serif = bool((i // 8) % 2)
                damage = 15 if i >= 16 else 0
                photo = ink.snapshot(phrasing, serif=serif, damage=damage)
                raw = png(photo)
                source = dict(
                    id=c.digest(b"public/" + raw),
                    png=c.digest(raw),
                    rgb=ink.visual_hash(photo),
                )
                record = dict(
                    source,
                    ordinal=i,
                    title=x,
                    family=family,
                    rank=key(x),
                    form=i % 8,
                    wording=phrasing,
                    serif=serif,
                    damage=damage,
                    reverse=bool(j),
                    language=lang,
                    present=True,
                )
                yield source, raw, record


def inputs(name, book, run, cases, archive, sources):
    if name == "previous":
        with ZipFile(archive) as photos:
            for r, w in zip(cases, back.outputs(run, "fresh"), strict=True):
                assert all(w[k] == v for k, v in r.items())
                yield r, t.picture(photos.read(r["png"] + ".png"), r), w
    elif name == "commons":
        for (r, raw, _), y in zip(public(book), sources["requests"], strict=True):
            assert r == y
            yield r, t.picture(raw, r), None
    else:
        raise ValueError(name)


def edition(name):
    if name == "previous":
        return t.v.volume.library()
    if name == "commons":
        return atlas_book.open_book()
    raise ValueError(name)


def outputs(name, record):
    fn = name + ".jsonl.gz"
    return c.consume(W / fn, record["files"][fn])
