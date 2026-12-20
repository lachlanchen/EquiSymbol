"""One fit-only course for the three continuations.

No learned inputs or raw sentences in the public report. The directed-pair
check rebuilds each original question from the partner's actual answer cells.
"""

from __future__ import annotations

from hashlib import sha256
from time import perf_counter
import sys

import numpy as np

from research import schedule_stream_visible as sched
from research import stream_parallel as raw
from research import stream_visual_dialogue as data
from research.glyph_law import inputs as training
from research.stream_legend import read, sha, write
from . import news, prediction

HERE = news.PUBLIC
PRIVATE = news.LOCAL
PLAN = HERE / "protocol.md"
PROTOCOL = "af431b3560027ff1bf0fab3d72a58640e7294815bca530d4330ec0c5ef2ba447"
OUT = HERE / "course.json"
FILE = PRIVATE / "course.npz"
SEED = 603520
EXTRA = np.dtype([("target", "<u2"), ("corpus", "u1"), ("destination", "u1")])
NAMES = ("news", "opus", "ted")
ORDER = ("en", "zh")
EXPECTED = dict(news=353885, ted=384504, opus=783346)
CHECK = (
    "research/paired_meaning/course.py",
    "research/paired_meaning/prediction.py",
    "research/paired_meaning/news.py",
    "research/stream_parallel.py",
    "research/stream_turns.py",
    "research/stream_episodes.py",
    "research/stream_visual_dialogue.py",
    "research/stream_visual_dialogue.cpp",
    "research/stream_reply_spans.py",
    "research/stream_reply_spans.cpp",
    "research/schedule_stream_visible.py",
    "research/stream_visible_training.py",
    "research/glyph_law/inputs.py",
)


def links(panel):
    if not __debug__ or sha(PLAN) != PROTOCOL or not news.verify(panel)["qualified"]:
        raise ValueError("Require the signed study and qualified WMT21 reservation")
    return dict(
        protocol=PROTOCOL,
        panel=panel,
        source=data.SOURCE,
        storage=sched.plan.INDEX,
        training=training.BATCHES,
        seed=SEED,
        code={f: sha(f) for f in CHECK},
    )


def paired(x, y, items):
    """Check both directions, including variable prompt wording, with no generation."""
    n = len(items)
    if n % 2 or x.shape[0] != n or y.shape[0] != n:
        raise ValueError("Unpaired requests")
    rows = np.arange(n)
    u = items["s"].astype(np.int64)
    v = items["t"].astype(np.int64)
    end = data.END
    if not (
        (u > 4).all()
        and (v > 1).all()
        and (x[:, 0] == end + 1).all()
        and (x[:, 1] == end + 2).all()
        and (x[rows, u - 2] == end).all()
        and (x[rows, u - 1] == end + 3).all()
        and (y[rows, v - 1] == end).all()
    ):
        raise ValueError("Invalid translation boundaries")
    prompts = [
        a[2 : k - 2].tobytes().decode("utf-32-le") for a, k in zip(x, u, strict=True)
    ]
    values = [
        a[: k - 1].tobytes().decode("utf-32-le") for a, k in zip(y, v, strict=True)
    ]
    for i in range(0, n, 2):
        en, zh = values[i : i + 2]
        h = raw.key(raw.key(raw.norm(en)) + raw.key(raw.norm(zh)))
        if prompts[i] != raw.prompt("en", zh, h[0]) or prompts[i + 1] != raw.prompt(
            "zh", en, h[1]
        ):
            raise ValueError(
                "Partner is not the exact source in its original direction"
            )


def verify_views(archive, source, items):
    """Read short contiguous blocks of one private training file at a time."""
    table = data.original.table(source)
    tokens = data.original.symbols(source)
    assert len(items) == len(table) and not len(items) % 2
    assert (items["kind"] == 2).all()
    assert np.array_equal(table["family"][::2], table["family"][1::2])
    assert np.array_equal(table["n"], items["n"])
    assert np.array_equal(items["where"] - items["where"][0], table["offset"])
    for j in range(0, len(items), 512):
        part = items[j : j + 512].copy()
        part["where"] -= items["where"][0]
        x, y = archive.gather(tokens, part, int(part["s"].max()), int(part["t"].max()))
        paired(x, y, part)
    print("aligned", source["task"], len(items) // 2, flush=True)


def delivery(meta, sheet):
    items = np.load(data.HERE / "fit.npy", mmap_mode="r", allow_pickle=False)
    ids = np.flatnonzero(sheet.kind == sched.SOURCES.index("parallel"))
    turns = data.original.rows("fit", meta)[items["row"][ids]]
    assert len(turns) == len(ids) == 2 * sum(EXPECTED.values())
    assert (ids < len(items)).all()
    tags = np.zeros(len(sheet), dtype="u1")
    archive = data.Archive()
    for f, source in enumerate(meta["sources"]):
        if not source["task"].startswith("parallel/") or source["part"] != "fit":
            continue
        title = source["task"].split("/")[1]
        idx = np.flatnonzero(turns["file"] == f)
        assert len(idx) == EXPECTED[title] * 2
        serial = turns["row"][idx]
        order = np.argsort(serial, kind="stable")
        assert np.array_equal(serial[order], np.arange(len(idx)))
        selected = ids[idx[order]]
        verify_views(archive, source, items[selected])
        tags[selected] = 1 + 2 * NAMES.index(title) + (serial[order] % 2).astype("u1")
    assert np.array_equal(tags > 0, sheet.kind == sched.SOURCES.index("parallel"))
    return tags


def selection(sheet, group, tags):
    """Every parallel request, one eighth per other collection in independent shuffles."""
    selected = []
    counts = {}
    streams = np.random.SeedSequence(SEED).spawn(len(sched.SOURCES))
    for k, name in enumerate(sched.SOURCES):
        use = sheet.kind == k
        idx = np.flatnonzero(use & (group >= 0)).astype("<u4")
        n = len(idx)
        if name == "parallel":
            assert np.all(tags[idx] > 0) and int(use.sum()) == n
        else:
            idx = np.random.default_rng(streams[k]).permutation(idx)[::8]
            assert not tags[idx].any()
        counts[name] = dict(total=int(use.sum()), eligible=n, **sheet.amounts(idx))
        selected.append(idx)
    return np.concatenate(selected), counts


def table(sheet, tags, idx, groups):
    """Arrange real comparisons within direction, collection and similar geometry."""
    width = np.searchsorted(sched.S, sheet.output[idx].astype("i4") + 3)
    width[tags[idx] == 0] = 0
    assert np.all(width < len(sched.S))
    illustrated = sheet.kind[idx] == len(sched.SOURCES) - 1
    row_kind = np.where(illustrated, -1, tags[idx].astype("i4"))
    rng = np.random.default_rng([SEED, 711])
    joint = (
        (groups[idx].astype("i4") * len(sched.S) + width) * (2 + 2 * len(NAMES))
        + row_kind
        + 1
    )
    shuffle = rng.permutation(len(idx))
    order = shuffle[np.argsort(joint[shuffle], kind="stable")]
    rows = idx[order].copy()
    keys = joint[order]
    edges = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(keys)]
    blocks = []
    labels = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        group, w = divmod(int(keys[a]), 2 + 2 * len(NAMES))
        rectangle, wi = divmod(group, len(sched.S))
        si, ti = divmod(rectangle, len(sched.T))
        s, t = int(sched.S[si]), int(sched.T[ti])
        target = int(sched.S[wi]) if w > 1 else 0
        total = 2 * min(sched.capacity(s, t), 65536 // max(1, target))
        pos = np.arange(0, b - a, total)
        block = np.zeros(len(pos), sched.ROW)
        block["p"] = a + pos
        block["n"] = np.minimum(total, b - a - pos)
        block["s"], block["t"], block["method"] = s, t, int(w == 0)
        out = np.zeros(len(pos), EXTRA)
        if w > 1:
            out["target"], out["corpus"], out["destination"] = (
                target,
                1 + (w - 2) // 2,
                1 + (w - 2) % 2,
            )
        here = rows[a:b]
        for field, col in (
            ("active", sheet.length),
            ("inputs", sheet.source),
            ("outputs", sheet.output),
        ):
            block[field] = np.add.reduceat(col[here], pos, dtype=np.uint32)
        blocks.append(block)
        labels.append(out)
    batches = np.concatenate(blocks)
    permutation = rng.permutation(len(batches))
    return sched.Schedule(rows, batches[permutation]), np.concatenate(labels)[
        permutation
    ]


def identify(plan, extra):
    digest = sha256()
    for x in plan.rows, plan.batch, extra:
        digest.update(x.tobytes())
    return digest.hexdigest()


def stress(plan, extra):
    b = plan.batch
    n = (b["n"].astype("int64") + 1) // 2
    t = extra["target"].astype("int64")
    aux = t > 0
    assert aux.any() and (~aux).any()
    idx = training.stressful(plan)
    for k, q in (
        ("contrast", n * n * aux),
        ("translation_width", t),
        ("translation_slots", t * n),
        ("two_views", aux * n * (b["s"] + b["t"] + t)),
        ("parallel_actions", aux * b["active"]),
    ):
        idx[k] = int(q.argmax())
    return idx


def check_course(sheet, tags, idx, plan, extra):
    b = plan.batch
    a = np.argsort(b["p"])
    assert np.array_equal(np.sort(plan.rows), np.sort(idx))
    assert np.unique(idx).size == len(idx)
    assert len(extra) == len(b) and len(idx) == b["n"].sum()
    assert np.array_equal(b["p"][a], np.r_[0, np.cumsum(b["n"][a])[:-1]])
    out = {k: [0, 0] for k in NAMES}
    for i, row in enumerate(b):
        ids = plan.rows[row["p"] : row["p"] + row["n"]]
        assert len(ids) == row["n"] and len(ids) > 0
        assert (
            row["inputs"] == sheet.source[ids].sum()
            and row["outputs"] == sheet.output[ids].sum()
        )
        assert row["active"] == sheet.length[ids].sum() > 0
        assert (
            sheet.source[ids].max() <= row["s"] and sheet.length[ids].max() <= row["t"]
        )
        assert (
            (sheet.kind[ids] == len(sched.SOURCES) - 1) == bool(row["method"])
        ).all()
        target, corp, dest = map(int, extra[i])
        if target:
            assert (tags[ids] == 2 * (corp - 1) + dest).all() and not row["method"]
            assert target >= int(sheet.output[ids].max()) + 3
            out[NAMES[corp - 1]][dest - 1] += len(ids)
        else:
            assert not tags[ids].any() and not corp and not dest
        halves = [plan.half(i, j) for j in range(2)]
        active = np.concatenate([h[:-1] if ghost else h for h, ghost in halves])
        assert np.array_equal(ids, active)
    n = b["n"][extra["target"] > 0].astype("i4")
    halves = np.stack([n // 2, n - n // 2])
    scored = halves >= prediction.MINIMUM
    return dict(
        destination_order=list(ORDER),
        requests=out,
        parallel_updates=len(n),
        admitted_halves=int(scored.sum()),
        compared=int(halves[scored].sum()),
        tiny=int(halves[~scored].sum()),
        directed_candidates=int(2 * np.square(halves[scored].astype("int64")).sum()),
    )


def restored(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Require the original course")
    x = read(OUT)
    if links(x["bindings"]["panel"]) != x["bindings"] or sha(FILE) != x["file"]:
        raise ValueError("Changed projection")
    with np.load(FILE, allow_pickle=False) as f:
        plan = sched.Schedule(f["rows"], f["batch"])
        extra = f["extra"]
    assert extra.dtype == EXTRA and extra.shape == plan.batch.shape
    assert plan.describe() == x["schedule"] and stress(plan, extra) == x["stress"]
    assert identify(plan, extra) == x["order"]
    return plan, extra


def main(panel):
    start = perf_counter()
    owner = training.bounds(8, False)
    if FILE.exists() or OUT.exists():
        raise ValueError("Preserve the verified course")
    binding = links(panel)
    sched.seal(training.BATCHES)
    meta = data.strict()
    data.checked(sched.plan.INDEX)
    sheet = sched.sheet("fit", meta)
    assert len(sheet) > 0
    tags = delivery(meta, sheet)
    groups = sheet.groups()
    chosen, counts = selection(sheet, groups, tags)
    plan, extra = table(sheet, tags, chosen, groups)
    audit = check_course(sheet, tags, chosen, plan, extra)
    assert audit["requests"] == {k: [v, v] for k, v in EXPECTED.items()}
    assert audit["compared"] + audit["tiny"] == 2 * sum(EXPECTED.values())
    assert binding == links(panel)
    assert not FILE.exists() and not OUT.exists()
    temp = FILE.with_suffix(".part")
    with temp.open("xb") as f:
        np.savez(f, rows=plan.rows, batch=plan.batch, extra=extra)
    cost = training.receipt(owner, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    report = dict(
        bindings=binding,
        collections=counts,
        audit=audit,
        schedule=plan.describe(),
        stress=stress(plan, extra),
        order=identify(plan, extra),
        file=sha(temp),
        cost=cost,
    )
    temp.rename(FILE)
    write(OUT, report)
    restored(sha(OUT))
    print("verified", report["schedule"], report["audit"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
