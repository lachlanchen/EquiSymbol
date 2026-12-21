"""Source projection for the entire TextVQA validation set. No answer columns."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

from equisymbol.visual_dialogue import ink, prompt
from research.reading_field import fetch
from research.visual_dialogue import common as c, corpus, learn, prepare
from . import edition, study as s

INPUT = edition.ROOT / "inputs"
FIELDS = ["question_id", "image_id", "image", "question", "set_name"]
SUFFIX = "\nAnswer the question using a single word or phrase."
STAGE = "sources"
COMPATIBLE = (
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "merges.txt",
    "vocab.json",
    "chat_template.json",
)


def bindings():
    return s.bind(
        *prepare.CODE,
        s.R / "sources.py",
        s.R / "edition.py",
        c.R / "corpus.py",
        learn.CODE,
        edition.META,
        fetch.PATH,
        Path("research/reading_field/fetch.py"),
        *(
            c.E / (f + ".json")
            for f in ("training", "planes-fit", "panel", "planes-panel")
        ),
    )


def processor():
    from transformers import AutoProcessor

    props = fetch.spec()
    identical = {}
    for name in COMPATIBLE:
        x, y = fetch.PRIOR / name, fetch.SOURCE / name
        fetch.verify(y, props["files"][name])
        if x.read_bytes() == y.read_bytes():
            identical[name] = "bytes"
        elif name == "chat_template.json" and c.read(x) == c.read(y):
            identical[name] = "parsed JSON"
        else:
            raise ValueError("Different processor " + name)
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    prepare.address(proc)
    return proc, identical


def source_rows():
    import pyarrow.parquet as pq

    ids = set()
    for path in edition.shards():
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=16, columns=FIELDS, use_threads=False
        ):
            assert set(batch.schema.names) == set(FIELDS)
            for row in batch.to_pylist():
                i = row["question_id"]
                if row["set_name"] != "val" or i in ids or not row["question"].strip():
                    raise ValueError("Unexpected edition or duplicate question ID")
                ids.add(i)
                yield row
    if len(ids) != s.N:
        raise ValueError("Missing requests")


def fit_check():
    data = corpus.training(s.TRAIN)
    keys = dict(raw=set(), normalized=set(), images=set(), combined=set())
    with prepare.Planes("fit", s.FIT) as fit:
        assert fit.meta["receipt"] == s.TRAIN and len(fit.turns) == len(data) == 32768
        for i, (src, t) in enumerate(zip(data, fit.turns, strict=True)):
            assert (
                t["row"] == i and t["task"] == src["task"] and t["y"][-1] == prompt.END
            )
            if not all(0 <= j < prompt.PAD for j in t["y"][:-1]):
                raise ValueError("Answer outside alphabet")
            q = src["question"]
            keys["raw"].add(q)
            keys["normalized"].add(c.identity(q))
            for plane in t["student"]["planes"]:
                keys["images"].add(plane["rgb"])
                keys["combined"].add((plane["rgb"], c.identity(q)))
        order = learn.summary(fit.turns, learn.plan(fit.turns))
        assert order["steps"] == 2048 and order["responses"] == 589192
        summary = dict(
            order=order,
            fit=fit.meta["counts"],
            questions=len(keys["raw"]),
            images=len(keys["images"]),
        )
    del data
    with prepare.Planes("panel", s.REPLAY) as old:
        assert (
            old.meta["receipt"] == s.CASES and old.meta["requests"]["n"] == s.PREVIOUS
        )
        keys["older_images"] = {
            p["rgb"]
            for r in old.turns
            for turn in r["variants"].values()
            for p in turn["planes"]
        }
        summary["retention"] = old.meta["counts"]
    return keys, summary


def decode(data):
    """Read the primary photograph in this authenticated file edition."""
    from io import BytesIO
    from PIL import Image

    try:
        return ink.photo(data)
    except ValueError:
        if not isinstance(data, bytes) or not 0 < len(data) <= 32 << 20:
            raise
        with Image.open(BytesIO(data), formats=("JPEG",)) as f:
            if not (
                f.format == "MPO"
                and f.n_frames == 2
                and f.mode == "RGB"
                and f.tell() == 0
                and f.getexif().get(274, 1) == 1
                and f.width * f.height <= ink.MAX_PIXELS
                and max(f.size) <= 16384
            ):
                raise
            return f.convert("RGB")


def present(row, i, bank, keys):
    question = row["question"]
    images = decode(row["image"]["bytes"])
    text = question + SUFFIX
    page = bank.plane(images, prompt.PAGE)
    asked = bank.plane(ink.snapshot(prompt.drawable(text)), prompt.ASK)
    drawn = bank.turn(prompt.roles(text, True, True), [page, asked])
    typed = bank.turn(prompt.roles(text, True, False), [page])
    photo = page["rgb"]
    overlap = dict(
        raw=question in keys["raw"],
        normalized=c.identity(question) in keys["normalized"],
        images=photo in keys["images"],
        combined=(photo, c.identity(question)) in keys["combined"],
        older_images=photo in keys["older_images"],
    )
    return dict(
        task="textvqa",
        row=i,
        id=row["question_id"],
        image_id=row["image_id"],
        source=c.digest(row["image"]["bytes"]),
        rgb=photo,
        question=c.digest(question),
        printed=asked["rgb"],
        overlap=overlap,
        clean=not (overlap["images"] or overlap["normalized"]),
        variants={"photograph": drawn, "typed": typed},
    )


def counts(turns):
    return dict(
        rows=len(turns),
        clean=sum(x["clean"] for x in turns),
        image_ids=len({x["image_id"] for x in turns}),
        images=len({x["rgb"] for x in turns}),
        identical_questions=len(turns) - len({x["question"] for x in turns}),
        overlap={k: sum(x["overlap"][k] for x in turns) for k in turns[0]["overlap"]},
        photo_questions=Counter(
            str(k) for k in Counter(r["rgb"] for r in turns).values()
        ),
        **prepare.collect(turns),
    )


def verify(turns):
    if len(turns) != s.N or len({r["id"] for r in turns}) != s.N:
        raise ValueError("Wrong number of questions")
    for i, r in enumerate(turns):
        x, y = (r["variants"][v] for v in s.MODES)
        assert (
            i == r["row"]
            and r["task"] == "textvqa"
            and set(r["variants"]) == set(s.MODES)
        )
        assert (
            len(y["planes"]) == 1
            and len(x["planes"]) == 2
            and x["planes"][:1] == y["planes"]
        )
        assert (
            x["planes"][0]["rgb"] == r["rgb"] and x["planes"][1]["rgb"] == r["printed"]
        )
        assert all(
            0 < p["n"] <= limit
            for p, limit in zip(x["planes"], (prompt.PAGE, prompt.ASK))
        )
        assert all(len(t["ids"]) <= prompt.MAX_PREFIX for t in (x, y))
        ov = r["overlap"]
        assert r["clean"] == (not (ov["images"] or ov["normalized"]))


class Transfer(prepare.Planes):
    def __init__(self, pin):
        self.meta = s.read(STAGE, pin)
        f = self.meta["files"]
        self.turns = list(c.consume(INPUT / "turns.jsonl.gz", f["turns.jsonl.gz"]))
        verify(self.turns)
        if (
            c.orjson.loads(
                c.orjson.dumps(counts(self.turns), option=c.orjson.OPT_NON_STR_KEYS)
            )
            != self.meta["transfer"]
        ):
            raise ValueError("Projection changed")
        self.path = c.check(INPUT / "surfaces", f["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=16)(self._uncached)


def project(out, proc, keys, tick):
    rows = []
    with (out / "surfaces").open("xb") as fd:
        bank = prepare.Store(proc, fd)
        for i, row in enumerate(source_rows()):
            try:
                rows.append(present(row, i, bank, keys))
            except Exception as e:
                raise RuntimeError(f"Projection failed at original row {i}") from e
            if i == 0 or (i + 1) % 500 == 0:
                print(
                    "inputs",
                    i + 1,
                    fd.tell(),
                    round(c.cost(tick)["wall_s"], 2),
                    flush=True,
                )
        info = dict(distinct=len(bank.catalog), size=fd.tell(), raw=bank.raw)
    verify(rows)
    c.rows(out / "turns.jsonl.gz", rows)
    return info, counts(rows)


def main(protocol, spec):
    tick = s.begin(STAGE, cuda=False)
    assert protocol == s.PLAN and spec == edition.PIN and not INPUT.exists()
    bound = bindings()
    edition.scoring()
    keys, prior = fit_check()
    proc, compatible = processor()
    with TemporaryDirectory(dir=edition.ROOT) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir(mode=0o700)
        info, stats = project(out, proc, keys, tick)
        files = {n: c.sha(out / n) for n in prepare.FILES}
        out.rename(INPUT)
    s.publish(
        STAGE,
        tick,
        bound,
        transfer=stats,
        planes=info,
        files=files,
        prior=prior,
        compatible=compatible,
        source_fields=FIELDS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
