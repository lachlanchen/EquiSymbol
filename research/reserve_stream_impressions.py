"""Choose extra development paragraphs before learning a visual sharpening law."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys
import unicodedata
import numpy as np
from research import reserve_stream_page_fill as prior
from research import prepare_stream_pages as pages
from research import screen_stream_shaped as screen
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUB = pages.PUBLIC / "impressions"
HOME = pages.PRIVATE / "impressions"
DESIGN = PUB / "design.md"
RESULT = PUB / "sources.json"
WITNESS = HOME / "overlap.json"
RULE = "36be5ac67ce17c603d1dc6ef34c7a77978352088f839b0f4fb093db1c34200f5"
EARLIER = "fb76122f1f3c3beb8878b61744f8b39fa2477df384cd626efce6e2ef99175cd2"
FIT = "3abe2bcb3a2d44096fc41b2ed248bbf953a1391ba9cfdbb356f87fdc323e9a7c"
REPLAY = "08c0555724a85fb6fd2777ead5ed69c8c51e89c92ccb45f6d9c495a4214ba070"
HERE = "research/reserve_stream_impressions.py"
SEED = 8122801


def bind(pin):
    if not __debug__ or pin != RULE or sha(DESIGN) != pin or sha(prior.ROSTER) != EARLIER:
        raise ValueError("Require the original source and experiment registration")
    if sha(pages.PUBLIC / "fit.json") != FIT or sha(pages.PUBLIC / "ink-replay.json") != REPLAY:
        raise ValueError("Changed page encoder")
    deps = [
        HERE,
        prior.__name__.replace(".", "/") + ".py",
        *screen.BOUND,
        "research/reserve_stream_shaped.py",
        "research/stream_page_schedule.py",
        "research/stream_visual_pretraining.py",
    ]
    return dict(
        archive=screen.ARCHIVE,
        rule=RULE,
        earlier=EARLIER,
        fit=FIT,
        replay=REPLAY,
        unicode=unicodedata.unidata_version,
        files={k: sha(k) for k in deps},
    )


def tag(name, j):
    return sha256(f"impressions/{SEED}/{name}/{j}".encode()).hexdigest()


def intervals(text, rank):
    """The paragraph convention with one printed site for each scalar."""
    rng = np.random.Generator(np.random.PCG64(int(rank[:16], 16)))
    result = []
    for group, n in zip(
        np.array_split(np.arange(len(text)), len(prior.STEPS)), prior.STEPS, strict=True
    ):
        options = [
            i
            for i in range(int(group[0]) + 1, int(group[-1]) - n + 1)
            if all(unicodedata.category(c)[0] in "LN" for c in text[i : i + n])
        ]
        if not options:
            return
        start = options[int(rng.integers(len(options)))]
        result.extend(range(start, start + n))
    assert len(result) == len(set(result)) == 16
    return result


def paragraph(dataset, k, j):
    segment = dataset.pull(np.array([[k, j]], dtype="<u8"))[0]
    return prior.start_page(segment)


def first_pool(codec, info):
    tests, meta = prior.plan.validation(info)
    assert meta == read(prior.SCHEDULE)["dev"]
    old = prior.enrolled(EARLIER)
    source = prior.Pages(codec, "dev")
    ledger = []
    seen = set()
    texts = []
    samples = {}
    for k, (name, ix) in enumerate(zip(pages.GROUPS, tests, strict=True)):
        total = info["dev"]["groups"][name]["pages"]
        blocked = {int(j) for j in ix[:, 1]} | {r["window"] for r in old if r["source"] == name}
        invalid = {j + d for j in blocked for d in (-1, 0, 1)}
        stat = Counter()
        rng = np.random.Generator(np.random.PCG64(SEED + k))
        for j in map(int, rng.permutation(total)):
            if j in invalid:
                stat["excluded"] += 1
                continue
            text = paragraph(source, k, j)
            if not text or len(filtered := screen.panel.retained(text)) < 96:
                stat["short"] += 1
                continue
            rank = tag(name, j)
            holes = intervals(text, rank)
            if not holes:
                stat["gaps"] += 1
                continue
            clean = "".join(map(chr, filtered))
            words = {clean[i : i + screen.WIDTH] for i in range(len(clean) - screen.WIDTH + 1)}
            if not seen.isdisjoint(words):
                stat["overlap"] += 1
                continue
            seen.update(words)
            invalid.update((j - 1, j + 1))
            ledger.append(
                dict(
                    index=len(ledger),
                    collection=name,
                    window=j,
                    rank=rank,
                    cells=len(text),
                    passage=sha256(text.encode()).hexdigest(),
                    holes=holes,
                )
            )
            texts.append(text)
            stat["chosen"] += 1
            if stat["chosen"] == 128:
                break
        print(name, stat["chosen"], flush=True)
        samples[name] = dict(events=stat, eligible=stat["chosen"], dev=total)
    return ledger, texts, samples


def filter_pool(info, codec, texts):
    omit = read(pages.DROPPED)
    pools = pages.reader(codec, "fit")
    n = len(texts)
    values = texts + screen.probes(codec, pools, omit)
    match = screen.Screen(values)
    seen = np.zeros(len(values), bool)
    proofs = {}
    stats = {}
    for k, name in enumerate(pages.GROUPS):
        begin = perf_counter()
        count, hits = match.run(pools, k, omit[name])
        control = info["fit"]["groups"][name]
        assert (
            hits[n + k, 0] > 0
            and count["records"] == control["records"]
            and count["glyphs"] == control["glyphs"]
        )
        proofs[name] = match.confirm(codec, pools.inputs[k], hits, values)
        assert len(proofs[name]) == int((hits[:, 0] > 0).sum())
        seen |= hits[:, 0] > 0
        stats[name] = dict(
            **count, matched=int((hits[:n, 0] > 0).sum()), probe=True, seconds=perf_counter() - begin
        )
        print(
            name,
            stats[name]["matched"],
            int(seen[:n].sum()),
            round(stats[name]["seconds"], 2),
            flush=True,
        )
    totals = {k: sum(v[k] for v in stats.values()) for k in screen.FIELDS}
    assert totals["records"] == 9258002 and totals["glyphs"] == 14692328578 and seen[n:].all()
    return seen[:n].tolist(), dict(collections=stats, totals=totals), proofs


def main(pin):
    start = perf_counter()
    cg = cpu()
    bind0 = bind(pin)
    if WITNESS.exists() or RESULT.exists():
        raise FileExistsError("Keep the sealed comparison")
    info = pages.authenticated(screen.ARCHIVE)
    codec, _ = pages.lexicon()
    rows, texts, samples = first_pool(codec, info)
    excluded, run, proof = filter_pool(info, codec, texts)
    counts = Counter()
    chosen = []
    for r, bad in zip(rows, excluded, strict=True):
        name = r["collection"]
        if bad:
            samples[name]["excluded"] = samples[name].get("excluded", 0) + 1
        elif counts[name] < 64:
            chosen.append(r)
            counts[name] += 1
    for name in pages.GROUPS:
        samples[name].update(kept=counts[name], shortfall=64 - counts[name])
    write(WITNESS, dict(candidates=rows, excluded=excluded, checks=proof))
    assert bind(pin) == bind0
    cost = receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        RESULT,
        dict(
            bindings=bind0,
            sources=samples,
            rows=chosen,
            witness=sha(WITNESS),
            run=run,
            candidates=len(rows),
            excluded=sum(excluded),
            selected=len(chosen),
            cost=cost,
        ),
    )
    print("panel", sha(RESULT), len(chosen), sum(excluded), cost, flush=True)


def open_panel(pin):
    if not pin or sha(RESULT) != pin:
        raise ValueError("Authenticate the panel")
    report = read(RESULT)
    assert report["bindings"] == bind(RULE) and report["witness"] == sha(WITNESS)
    proof = read(WITNESS)
    codec, _ = pages.lexicon()
    source = prior.Pages(codec, "dev")
    counts = Counter()
    assert len(report["rows"]) == report["selected"]
    for r in report["rows"]:
        i = r["index"]
        assert proof["candidates"][i] == r and not proof["excluded"][i]
        name = r["collection"]
        k = pages.GROUPS.index(name)
        text = paragraph(source, k, r["window"])
        assert text and r["rank"] == tag(name, r["window"])
        assert r["holes"] == intervals(text, r["rank"]) and r["cells"] == len(text)
        assert r["passage"] == sha256(text.encode()).hexdigest()
        counts[name] += 1
        assert counts[name] <= 64
        yield r, text


if __name__ == "__main__":
    main(*sys.argv[1:])
