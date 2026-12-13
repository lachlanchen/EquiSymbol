"""Run a full CPU visual round trip on the first eligible page of each held work."""

from collections import Counter
from statistics import median
import gc
from hashlib import sha256
import sys
from time import perf_counter

from radial import stream_page_writer as serve
from research import check_stream_neighbor as check
from research import register_stream_neighbor as source
from research.stream_neighbor_sources import read, write, cpu, receipt, sha, load_rows

RESULT = source.PUB / "cpu.json"
PRIVATE = source.ROOT / "workbench"


def examples(pin):
    if not __debug__ or sha(check.VERIFY) != pin:
        raise ValueError("Require the full independent panel audit")
    audit = read(check.VERIFY)
    assert audit["code"] == sha(check.__file__)
    old = check.grade.verified(audit["result"])
    assert old["decision"]["option"] == "displace"
    _, meta, requests, answers = check.run.frozen(old["freeze"])
    pages = list(load_rows(source.PAGES, meta["private"][source.PAGES.name]))
    chosen = {}
    for p in pages:
        if p["pairs"]:
            chosen.setdefault(p["group"], p["id"])
    raw = {}
    for p, (m, b, _) in zip(
        pages, source.material.examples(source.source.INVENTORY, "test"), strict=True
    ):
        assert m["source"] == p["source"]
        if p["id"] in chosen.values():
            raw[p["id"]] = b
    assert len(raw) == len(chosen) == 3
    sets = {k: [] for k in raw}
    labels = load_rows(check.grade.GRADES, old["records"])
    with source.pictures() as picture:
        for (mode, q), v, y in zip(requests, labels, answers, strict=True):
            k = v["source"]
            if k not in raw or mode != "page" or v["layer"] != "automatic":
                continue
            assert v["id"] == y["id"]
            if q is None:
                assert v["status"] == "missing_repeat" and not v["grades"]["displace"]["success"]
                continue
            assert v["status"] == "available"
            form = source.phrasing.EXTERNAL[v["language"]][v["form"]][source.ROLES.index(v["role"])]
            sets[k].append(
                (
                    form,
                    picture(v["provided"]),
                    q.prompt,
                    y["answers"]["displace"],
                    v,
                    picture(v["target"]).digest if v["target"] is not None else None,
                )
            )
    assert sorted(map(len, sets.values())) == [45, 48, 48]
    pages = {p["id"]: p for p in pages}
    return [(pages[k], raw[k], sets[k]) for k in raw]


def check_wire(joint, x):
    z = serve.dumps(joint.encode(x))
    y = joint.read(serve.loads(z, joint)).cells
    assert y.strip_labels() == x.strip_labels()
    return y, sha256(z).hexdigest()


def perform(data, basis):
    start = perf_counter()
    compact = basis == "int8"
    agent, card = serve.Model.load(
        serve.HERE / (serve.CARD if compact else serve.AGENT),
        expected=serve.INT8 if compact else serve.NATIVE,
        basis=basis,
        device="cpu",
        books=True,
        with_shelf=False,
    )
    result = []
    totals = Counter()
    dt = []
    try:
        writer = serve.PageWriter.attach(agent, card)
        joint = writer.joint
        restore = perf_counter() - start
        for p, blob, cases in data:
            stamp = perf_counter()
            scan = writer.read(blob)
            detect = perf_counter() - stamp
            assert scan.glyphs.fingerprint == p["automatic_hash"]
            assert all(
                tuple(cell.box) == m.rect for cell, m in zip(scan.glyphs.cells, scan.boxes, strict=True)
            )
            line, wire = check_wire(joint, scan.glyphs)
            ticks = []
            for j, (form, cue, prompt, previous, ref, target) in enumerate(cases):
                question = serve.insert(joint, form, cue)
                restored, question_sha = check_wire(joint, question)
                t = perf_counter()
                ans = writer(scan if j % 2 == 0 else line, restored)
                seconds = perf_counter() - t
                dt.append(seconds)
                assert tuple(prompt) == ans.prompt
                output, proof = check_wire(joint, ans.visual)
                correct = (
                    ans.result.stop == "eos"
                    and len(output) == len(ans.result.addresses) == 1
                    and output.cells[0].digest == target
                )
                prior = ref["grades"]["displace"]
                agree = list(ans.result.actions) == previous["actions"]
                if agree:
                    assert prior["surface"] == output.fingerprint and correct == prior["success"]
                for indices, addr in zip(ans.positions(), ans.result.addresses, strict=True):
                    assert indices == tuple(
                        i for i, z in enumerate(line.cells) if z.digest == ans.source.cells[addr].digest
                    )
                totals.update(
                    dict(
                        cases=1,
                        actions=int(agree),
                        exact=int(correct),
                        old=int(prior["success"]),
                        gained=int(correct and not prior["success"]),
                        lost=int(not correct and prior["success"]),
                    )
                )
                ticks.append(
                    dict(
                        id=ref["id"],
                        query=question_sha,
                        agreement=agree,
                        target_hit=correct,
                        seconds=seconds,
                        raw=proof,
                        positions=ans.positions(),
                        stop=ans.result.stop,
                        logp=[s.logp for s in ans.steps],
                    )
                )
            result.append(
                dict(
                    source=p["source"],
                    cells=len(line),
                    missing=48 - len(ticks),
                    wire=wire,
                    detect_seconds=detect,
                    cases=ticks,
                )
            )
            print(basis, len(result), totals, flush=True)
    finally:
        agent.close()
    return dict(tally=totals, load_seconds=restore, median_seconds=median(dt), pages=result)


def workbench(data):
    """Keep one complete page and the first query from its facing set locally."""
    PRIVATE.mkdir(exist_ok=True)
    p, raw, cases = data[0]
    _, cue, _, _, ref, _ = cases[0]
    assert ref["pair"] == 0 and ref["cue"] == "alternate"
    sample = dict(sheet=serve.png(source.material.open_page(raw)), symbol=serve.png(cue.original()))
    files = {}
    for k, v in sample.items():
        dest = PRIVATE / (k + ".png")
        if not dest.exists():
            dest.write_bytes(v)
        assert sha(dest) == sha256(v).hexdigest()
        files[k] = sha(dest)
    return dict(page=p["source"], query_id=ref["id"], files=files)


def run(pin):
    start = perf_counter()
    cg = cpu()
    assert not RESULT.exists()
    data = examples(pin)
    local = workbench(data)
    rows = {}
    for label in ("direct", "int8"):
        rows[label] = perform(data, label)
        gc.collect()
    assert sha(check.VERIFY) == pin
    write(
        RESULT,
        dict(
            code=sha(__file__),
            cli=sha(serve.__file__),
            release=serve.READ,
            detector=serve.EYE,
            verified=pin,
            default_sample=local,
            measurements=rows,
            resources=receipt(cg, start),
        ),
    )
    print(sha(RESULT))


if __name__ == "__main__":
    run(*sys.argv[1:])
