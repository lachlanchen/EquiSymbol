"""Apply the same wide reader to all selected page photographs. No answer join."""

from contextlib import contextmanager
from io import BytesIO
import json
import sys
from time import perf_counter as now
from zipfile import ZipFile, ZipInfo

from equisymbol.document_eye import session, library, pages, spread
from research.reading_library.write import CORE
from research.reading_paths.write import COMPANION
from research.document_eye import package
from research.document_eye.study import s
from research.reading_shelf import study as v
from . import study as u, rank, encode
from .study import c, d

STAGE = "write"
FILES = (
    *(u.R / (k + ".py") for k in ("write", "rank", "encode")),
    *(u.path(k) for k in ("rank", "reservation", "vectors")),
    u.S / "spread.py",
    u.S / "library.py",
    *COMPANION,
    "research/reading_paths/write.py",
)


def inputs(pin):
    order = u.read("rank", pin)
    run, plan, jobs, prior = rank.inputs(order["vectors"])
    assert order["reservation"] == run["reservation"]
    old = d.read("native", prior[0]["native"])
    requests = u.rows(order, rank.ORDERS)
    labels = u.rows(plan, u.ADDRESSES)
    rows = {r["row"]: r for r in requests}
    places = {r["row"]: r for r in labels}
    assert (
        rows.keys() == places.keys()
        and len(rows) == len(requests) == len(labels) == plan["questions"]
    )
    return old["reader"], plan, jobs, run, rows, places


def selected(q, group, r, key):
    assert (
        q["row"] == r["row"] == key["row"]
        and q["ink"] == r["query"]
        and group["group"] == r["group"] == key["group"]
    )
    n = group["count"]
    assert n >= 2
    choices = {}
    for name, cast in r["order"].items():
        first, second = cast["two"]
        a, b = cast["pair"]["numbers"]
        assert (
            first != second
            and all(1 <= i <= n for i in (first, second))
            and 1 <= a < b <= n
        )
        choices.update(
            {
                name + "_one": [first],
                name + "_two": sorted((first, second)),
                name + "_pair": [a, b],
            }
        )
    left, right = key["pages"]
    assert (1 <= left < right <= n) == key["valid"]
    if key["valid"]:

        def replace(k, other):
            return next(
                (p for t in range(k, k + n) if (p := t % n + 1) not in (left, right)),
                other,
            )

        choices.update(
            both=[left, right],
            left=[left],
            right=[right],
            replace_first=[replace(left, right), right],
            replace_second=[left, replace(right, left)],
        )
    assert set(choices) == set(u.ALL if key["valid"] else u.SELECTION)
    return {k: choices[k] for k in u.ALL if k in choices}


@contextmanager
def visible(group, run):
    """Render only selected sheets, verifying them against the visual index."""
    meta = c.read(u.file(run, encode.stem(group) + ".json"))
    assert meta["group"] == group["group"] and len(meta["images"]) == group["count"]
    data = library.source(d.document(group))
    assert pages.sha(data) == group["sha"]
    with library.pdf(data) as doc:
        assert len(doc) == group["count"]

        def draw(i):
            img = library.render(doc, i - 1)
            assert pages.identity(img) == meta["images"][i - 1]
            return img

        yield draw


def assemble(draw, numbers, receive=None):
    photos = []
    for i in numbers:
        pic = draw(i)
        if receive is not None:
            receive(i, pic)
        photos.append(pic)
    if len(photos) == 2:
        im, cuts = spread.compose(*photos)
    else:
        (im,) = photos
        cuts = [dict(box=[0, 0, im.width, im.height], rgb=pages.identity(im))]
    return im, dict(
        rgb=pages.identity(im), size=list(im.size), cuts=cuts, numbers=numbers
    )


def run(out, app, group, vectors, rows, keys, binding, pin):
    cards = []
    with ZipFile(out, "w") as bank, visible(group, vectors) as draw:
        sources = {}

        def retain(i, pic):
            if i not in sources:
                raw = BytesIO()
                pic.save(raw, "PNG", compress_level=2)
                blob = raw.getvalue()
                bank.writestr(ZipInfo(f"source/{i}.png"), blob)
                sources[i] = c.digest(blob)

        for q in group["questions"]:
            i = q["row"]
            choices = selected(q, group, rows[i], keys[i])
            replies = {}
            media = {}
            for k, numbers in choices.items():
                im, item = assemble(draw, numbers, retain)
                media[k] = item
                rgb = item["rgb"]
                if rgb not in replies:
                    tic = now()
                    answer = app.ask(q["text"], page=im, mode="wide")
                    seconds = now() - tic
                    r = answer.record["written"]["wide"]
                    assert (
                        r["question"] == q["ink"]
                        and r["view"]
                        == rgb
                        == answer.record["evidence"]["source"]["rgb"]
                    )
                    assert (
                        r["limit"] == 96
                        and r["budget"] == 2560
                        and r["writer"] == "ink"
                    )
                    for file in CORE:
                        body = answer.files["wide-" + file]
                        assert c.digest(body) == r["files"][file]
                        bank.writestr(ZipInfo(f"{i}/{rgb}/{file}"), body)
                    r["files"] = {f: r["files"][f] for f in CORE}
                    replies[rgb] = dict(record=r, seconds=seconds)
                    del answer
                del im
            cards.append(dict(row=i, media=media, pixels=replies))
        bank.writestr(
            ZipInfo("records.json"),
            json.dumps(
                dict(
                    rank=pin,
                    bindings=binding,
                    group=group["group"],
                    invocation=c.cost(c.timeline())["invocation"],
                    cards=cards,
                    sources=sources,
                ),
                allow_nan=False,
            ).encode(),
        )


def name(g):
    return f"answers/volume-{g:03d}.zip"


def read(bank, bind, pin, g):
    record = json.loads(bank.read("records.json"))
    assert record["rank"] == pin and record["bindings"] == bind and record["group"] == g
    return record


def main(pin):
    import torch

    tick, bound = u.begin(STAGE, *FILES, *package.contract(), gpu=True)
    reader, plan, jobs, vectors, rows, keys = inputs(pin)
    folder = u.W / "answers"
    folder.mkdir(mode=0o700, exist_ok=True)
    assert not folder.is_symlink() and not folder.stat().st_mode & 0o077
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    started = now()
    times = []
    files = {}
    runs = set()
    logical = 0
    with session.open_reader(writer=True, pin=reader) as app:
        ready = now()
        metadata = app.about
        for g, group in enumerate(jobs):
            path = u.W / name(g)
            if not path.exists():
                c.install(
                    path, lambda h: run(h, app, group, vectors, rows, keys, bound, pin)
                )
            files[name(g)] = c.sha(path)
            with ZipFile(path) as z:
                report = read(z, bound, pin, g)
                assert len(report["cards"]) == len(group["questions"])
                runs.add(report["invocation"])
                for card in report["cards"]:
                    logical += len(card["media"])
                    times.extend(card["pixels"].values())
            print(g + 1, logical, len(times), round(now() - ready, 1), flush=True)
        measured = s.measure(before)
    assert logical == len(u.ALL) * plan["questions"] - len(u.CONTROLS) * plan["invalid"]
    u.publish(
        STAGE,
        tick,
        bound,
        rank=pin,
        model=metadata,
        files=files,
        invocations=len(runs),
        load_s=ready - started,
        emission=v.timing(times),
        logical=logical,
        actual=len(times),
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
