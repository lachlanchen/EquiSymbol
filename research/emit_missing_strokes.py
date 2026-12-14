"""Score an incomplete visual alphabet, with no access to the calibration draw."""

from __future__ import annotations
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from radial import stream_lost_signs as model
from radial.stream_typebank import Table, fingerprint
from research import grade_stream_stroke_recurrence as closed
from research import emit_stream_stroke_recurrence as previous
from research import reserve_stream_stroke_recurrence as source
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

ROOT = source.SOURCE / "missing"
LOCAL = source.LOCAL / "missing"
PLAN = "8410302d80afbeb20bb6675ee003d21395eaaabf84ba4d59d9904eef11f2b23a"
RESERVATION = "b96f60e0f3adaccb7c3354459838aa3f00830b9db6656dd3b89a4431f668626f"
SUPPORT = 801
N = 2257
FILE = ROOT / "optics.jsonl.gz"
OPTICS = ROOT / "optics.json"
EYES = previous.ARMS
VIEWS = ("original", "light")


def binding():
    return {
        str(p): sha(p)
        for p in (
            Path(__file__),
            Path(previous.__file__),
            Path(closed.__file__),
            Path(source.__file__),
            Path(model.__file__),
            Path("radial/stream_factor_code.py"),
            Path("radial/stream_typebank.py"),
            Path("radial/stream_stroke_recurrence.py"),
            Path("radial/stream_folio.py"),
            Path("research/stream_exam_kit.py"),
        )
    }


def order(bank, index):
    s = "retained-reference-v1/" + bank.cells[index].digest
    return sha256(s.encode("ascii")).digest(), index


def setup(closed_pin):
    if not __debug__ or sha(closed.OUT) != closed_pin or sha(ROOT / "design.md") != PLAN:
        raise ValueError("A previously graded comparison is required")
    final = read(closed.OUT)
    assert final["code"] == sha(closed.__file__) and sha(previous.FREEZE) == final["freeze"]
    prior = read(previous.FREEZE)
    assert prior["reservation"] == RESERVATION and prior["code"] == previous.method()
    assert sha(previous.OUTPUT) == prior["ledger"] and sha(previous.BINARY) == prior["package"]
    assert sha(previous.fit.FIT) == prior["fit"]
    bank, probes = source.inputs(RESERVATION)
    assert tuple(probes) == VIEWS and len(bank) == len(probes["original"]) == 2315
    assert sha(source.GOLD) == read(source.DATA)["truth"]
    assert sha(source.earlier.PAIRS) == read(source.earlier.SOURCE)["truth"]
    plan = read(source.GOLD)
    first = read(source.earlier.PAIRS)["targets"]
    pos, match = plan["query_positions"], plan["targets"]
    assert len(match) == len(set(match)) == len(probes["light"]) == N
    assert sorted(first) == list(range(len(bank))) and [first[i] for i in pos] == match
    identities = sorted(range(N), key=lambda i: order(bank, match[i]))
    selected = [match[i] for i in identities[:SUPPORT]]
    gallery = bank.take(selected)
    assert len({g.digest for g in gallery.cells}) == SUPPORT
    loc = {"original": [pos[i] for i in identities], "light": identities}
    return prior, bank, probes, selected, gallery, loc


def paired(pin):
    if sha(OPTICS) != pin:
        raise ValueError("Scores changed")
    r = read(OPTICS)
    assert r["bindings"] == binding() and r["plan"] == PLAN
    _, _, probes, _, gallery, loc = setup(r["closed"])
    assert gallery.fingerprint == r["gallery"]
    queries = {v: probes[v].take(loc[v]) for v in VIEWS}
    rows = list(load_rows(FILE, r["ledger"]))
    assert len(rows) == N
    for i, t in enumerate(rows):
        assert t["index"] == i and t["views"] == {v: queries[v].cells[i].digest for v in VIEWS}
        assert set(t["arms"]) == set(EYES)
    obs = {
        arm: {v: tuple(model.Proposal(**x["arms"][arm][v]) for x in rows) for v in VIEWS} for arm in EYES
    }
    return gallery, queries, obs


def main(closed_pin):
    start = perf_counter()
    cg = cpu()
    if OPTICS.exists() or FILE.exists():
        raise FileExistsError("preserve original proposals")
    prior, bank, probes, selected, gallery, loc = setup(closed_pin)
    nets, _, body = previous.restored(prior["fit"])
    assert sha256(body).hexdigest() == prior["package"]
    rows = [
        dict(index=i, views={v: probes[v].cells[loc[v][i]].digest for v in VIEWS}, arms={})
        for i in range(N)
    ]
    bits = {}
    for arm in EYES:
        t = perf_counter()
        # Same embedding batches as in the full study, with the smaller bank selected afterwards.
        whole = Table(previous.enroll(nets[arm], bank))
        assert all(whole.sha == prior["panels"][v][arm]["vectors"] for v in VIEWS)
        partial = Table(whole.gather(selected))
        info = dict(vectors=partial.sha, original_vectors=whole.sha, queries={})
        for v in VIEWS:
            q = previous.enroll(nets[arm], probes[v])
            a = whole.predict(q)
            assert sha256(a.packet).hexdigest() == prior["panels"][v][arm]["natural"]["packet"]
            d = partial.predict(q)
            assert partial.recover(d) == d.addresses
            choices = model.proposals(d)
            for j, x in enumerate(rows):
                p = choices[loc[v][j]]
                x["arms"].setdefault(arm, {})[v] = dict(index=p.index, cosine=p.cosine, lead=p.lead)
            info["queries"][v] = dict(
                vectors=fingerprint(q),
                ordinary=sha256(a.packet).hexdigest(),
                partial=sha256(d.packet).hexdigest(),
                n=len(q),
            )
        info["seconds"] = perf_counter() - t
        bits[arm] = info
        print("scores", arm, round(info["seconds"], 2), flush=True)
    r = dict(
        closed=closed_pin,
        plan=PLAN,
        reservation=RESERVATION,
        bindings=binding(),
        gallery=gallery.fingerprint,
        n=N,
        entries=len(gallery),
        ledger=save_rows(FILE, rows),
        systems=bits,
        cost=receipt(cg, start),
    )
    assert r["cost"]["swap_bytes"] == 0 and r["cost"]["seconds"] < 2400
    write(OPTICS, r)
    print(sha(OPTICS))


if __name__ == "__main__":
    main(*sys.argv[1:])
