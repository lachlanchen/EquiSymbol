"""Audit the actual CPU path, making the distinction between address and ink observable."""

from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys
import subprocess

from equisymbol.library import Dictionary, library
from radial.ilm.second_ink import SecondInk, draft
from radial.ilm.redraw import FOLDER
from radial.ilm.ink_margin import certificate
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Folio
from radial.stream_visible_reply import DRAW, LIFT
from research import emit_ilm_refinement as emit
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

BASE = emit.BASE / "inference"
PLAN = "5bdb47153e37f814c8a1c13c2f9c393d8840894b305b341d91cac97fb832a02e"
TITLE = BASE / "result.json"
SHELF = Path(".local/stream-v1/ilm/collection")
VARIANTS = ("original", "full", "rank4")
N = 64
RUNNER = r"""
from pathlib import Path
from time import perf_counter
import runpy,sys,json,resource
t=perf_counter()
seen=set()
def measure(kind,args):
    if kind=="open" and isinstance(args[0],str):
        if args[0].endswith((".safetensors",".json",".bin",".db",".bits")):
            seen.add(args[0])
sys.addaudithook(measure)
runpy.run_module('equisymbol.consult',run_name='__main__')
elapsed=perf_counter()-t
rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
root=Path.cwd()
modules=set()
for mod in list(sys.modules.values()):
    f=getattr(mod,"__file__",None)
    if not f: continue
    p=Path(f).resolve()
    if p.is_relative_to(root) and p.suffix=='.py' and p.is_file():
        modules.add(str(p.relative_to(root)))
data=set()
for name in seen:
    path=Path(name).resolve()
    if path.is_relative_to(root) and path.is_file():
        data.add(str(path.relative_to(root)))
print("RECEIPT",json.dumps(dict(modules=sorted(modules),assets=sorted(data),seconds=elapsed,kib=rss)))
"""


def bindings(pin):
    if not __debug__ or sha(BASE / "protocol.md") != PLAN:
        raise ValueError("Check timing protocol")
    return dict(
        plan=PLAN,
        freeze=pin,
        heads=emit.HEAD_PIN,
        code={
            p: sha(p)
            for p in (
                "equisymbol/library.py",
                "equisymbol/consult.py",
                "radial/ilm/ink_margin.py",
                "radial/ilm/second_ink.py",
                "research/replay_ilm_refinement.py",
            )
        },
    )


def records(pin):
    doc = emit.authenticated(pin)
    earlier = emit.earlier
    src = emit.raw.plan.Sources()
    reg, _, visits, _ = earlier.earlier.authenticated(earlier.PRIOR)
    wanted = iter(r for r in emit.ledger(doc) if r["split"] == "previous")
    requests = earlier.earlier.located.questions(src, reg)
    result = []
    for j, q in enumerate(islice(requests, N)):
        r = next(wanted)
        u = q.page.cells
        v = visits[j]
        assert (
            j == r["uid"]
            and r["question"] == u.fingerprint == v["question"]
            and r["page"] == v["visit"]["source"]
        )
        result.append((u, v, r))
    assert len(result) == N
    return result


def restore(keys, arm):
    f = emit.extract.file(arm)
    assert sha(f) == keys[arm]
    return f, keys[arm]


def separate(keys, u, v, arm, src):
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "prompt.html").write_bytes(sheet(u))
        out = directory / "reply"
        args = [
            sys.executable,
            "-c",
            RUNNER,
            "--question-stream",
            str(directory / "prompt.html"),
            "--writer",
            str(FOLDER),
            "--dictionary",
            str(SHELF),
            "--output",
            str(out),
        ]
        if arm != "original":
            file, pin = restore(keys, arm)
            args += ["--emission", str(file), "--emission-sha256", pin]
        t = perf_counter()
        got = subprocess.run(args, capture_output=True, text=True, timeout=180)
        duration = perf_counter() - t
        if got.returncode:
            raise RuntimeError(got.stderr[-2000:])
        r = json.loads(got.stdout.splitlines()[-1].removeprefix("RECEIPT "))
        assert r["seconds"] <= duration
        meta = read(out / "result.json")
        assert all(sha(out / k) == s for k, s in meta["files"].items())
        assert meta["subject"] == v["reference"] and meta["page"]["visual"] == v["visit"]["source"]
        strip = unpack((out / "answer.html").read_bytes())
        assert strip == Folio.read((out / "answer.png").read_bytes())
        trace = meta["answer"]["trace"]
        if arm != "original":
            pre = draft(strip, trace["emission"])
            assert pre == unpack((out / "draft.html").read_bytes())
            assert trace["emission"]["boundaries"] == read(out / "draft-events.json")
        return dict(
            arm=arm,
            uid=src["uid"],
            process=duration,
            **r,
            files=meta["files"],
            answer=strip.fingerprint,
            stop=meta["answer"]["stop"],
        )


def footprint(files, extras=()):
    paths = {str(Path(p).resolve().relative_to(Path.cwd())) for p in (*files, *extras)}
    sizes = {str(p): Path(p).stat().st_size for p in sorted(paths)}
    return dict(
        bytes=sum(sizes.values()), files={p: dict(bytes=n, sha=sha(p)) for p, n in sizes.items()}
    )


class Audit:
    def __init__(self, heads):
        self.heads = heads
        self.count = Counter()
        self.examples = {}
        self.sample = 0

    def probe(self, page, captured, original, actual):
        trial = self.sample
        self.sample += 1
        valid = captured.cells[0].nonzero().flatten().tolist()
        rows = Folio(tuple(page.positions[j] for j in valid))
        assert rows == page.cells
        variants = {}
        for k, head in self.heads.items():
            gate, logits = head.logits(captured.state.float(), captured.source.float())
            answers = captured.render([page], head)
            variants[k] = gate[0], logits[0][:, valid], answers[0]
        assert actual == variants["full"][2]
        for step, a in enumerate(original.decisions.events):
            self.count["events"] += 1
            if a.verb != DRAW:
                for _, _, emission in variants.values():
                    assert a == emission.decisions.events[step]
                continue
            self.count["draws"] += 1
            g = float(variants["full"][0][step])
            assert g == float(variants["rank4"][0][step])
            if g <= 0 or not valid:
                self.count["no_copy"] += 1
                assert all(z[2].decisions.events[step].verb == DRAW for z in variants.values())
                continue
            self.count["copy"] += 1
            vectors = []
            winners = []
            for k, (_, scores, z) in variants.items():
                event = z.decisions.events[step]
                vec = scores[step].tolist()
                i = max(range(len(vec)), key=vec.__getitem__)
                assert event.verb == LIFT and event.begin == event.end == valid[i]
                vectors.append(vec)
                winners.append(i)
            lo = list(map(min, *vectors))
            hi = list(map(max, *vectors))
            proof = certificate(rows, lo, hi)
            left, right = winners
            alias = rows.cells[left] == rows.cells[right]
            assert not proof.fixed_address or left == right
            assert not proof.fixed_ink or alias
            for i in (proof.rival, proof.different):
                if i is not None:
                    v = lo[:]
                    v[i] = hi[i]
                    assert max(range(len(v)), key=v.__getitem__) == i != proof.position
                    self.count["verified_witness"] += 1
            for key, yes in (
                ("same_address", left == right),
                ("same_ink", alias),
                ("fixed_ink", proof.fixed_ink),
                ("fixed_address", proof.fixed_address),
                ("address_only_change", alias and left != right),
                ("ink_changes", not alias),
            ):
                self.count[key] += int(yes)
                if yes and key not in self.examples:
                    self.examples[key] = dict(
                        uid=trial,
                        step=step,
                        source=rows.fingerprint,
                        positions=[valid[i] for i in winners],
                        images=[rows.cells[i].digest for i in winners],
                    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if TITLE.exists():
        raise FileExistsError(TITLE)
    bind = bindings(pin)
    examples = records(pin)
    keys = read(emit.FREEZE)["bindings"]["projection"]
    print("roster", len(examples), flush=True)
    cold = []
    sizes = {}
    for i in (0, 2):
        u, v, r = examples[i]
        for arm in VARIANTS:
            sample = separate(keys, u, v, arm, r)
            code = footprint(sample.pop("modules"))
            extra = [FOLDER / k for k in ("writer.safetensors", "projection.safetensors")]
            if arm != "original":
                extra.append(emit.extract.file(arm))
            assets = footprint(sample.pop("assets"), extra)
            bundle = dict(code=code, data=assets, bytes=code["bytes"] + assets["bytes"])
            assert sizes.setdefault(arm, bundle) == bundle
            cold.append(sample)
            print("cold", i, arm, sample["process"], flush=True)
    t = perf_counter()
    with closing(Dictionary(SHELF)) as pages:
        pipe = library(pages, folder=FOLDER)
        net = pipe.model
        original = net.pen
        writers = {a: SecondInk.load(original, *restore(keys, a)) for a in emit.HEADS}
        audit = Audit({a: w.head for a, w in writers.items()})
        writers["original"] = original
        restored = perf_counter() - t
        print("loaded", restored, flush=True)
        warm = {a: [] for a in VARIANTS}
        runs = {a: [] for a in VARIANTS}
        parity = {}
        for p in range(3):
            for arm in VARIANTS[p:] + VARIANTS[:p]:
                net.pen = writers[arm]
                stamps = []
                duration = []
                for u, v, r in examples:
                    t = perf_counter()
                    visit = pipe.visit(u)
                    answer = visit.write(net, maximum=128)
                    duration.append(perf_counter() - t)
                    assert (
                        visit.entry.page.fingerprint == r["page"]
                        and visit.reference.record() == v["reference"]
                    )
                    sig = answer.visual.fingerprint
                    control = r["replies"][arm]
                    item = dict(
                        uid=r["uid"],
                        question=r["question"],
                        page=r["page"],
                        answer=sig,
                        stop=answer.stop,
                        identical=control["answer"] == sig and control["stop"] == answer.stop,
                        cells=len(answer.visual),
                        inputs=len(u) + len(visit.entry.page) + 2,
                        reference=sha256(
                            json.dumps(visit.reference.record(), sort_keys=True).encode()
                        ).hexdigest(),
                    )
                    if arm != "original":
                        previous = draft(answer.visual, answer.trace["emission"])
                        item.update(previous=previous.fingerprint)
                    stamps.append(item)
                assert parity.setdefault(arm, stamps) == stamps
                warm[arm].append(sum(duration))
                runs[arm].append(duration)
                print(
                    "warm",
                    p,
                    arm,
                    round(warm[arm][-1], 3),
                    sum(i["identical"] for i in stamps),
                    flush=True,
                )

        for test in cold:
            row = parity[test["arm"]][test["uid"]]
            assert test["answer"] == row["answer"] and row["stop"] == test["stop"]
        for arm in emit.HEADS:
            assert all(
                a["previous"] == b["answer"]
                for a, b in zip(parity[arm], parity["original"], strict=True)
            )

        net.pen = SecondInk(original, audit.heads["full"], keys["full"], inspect=audit.probe)
        for u, _, r in examples:
            a = pipe.write(u, maximum=128)
            assert a.visual.fingerprint == parity["full"][r["uid"]]["answer"]
        assert audit.sample == N
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        TITLE,
        dict(
            bindings=bind,
            roster=N,
            packages=sizes,
            restore=restored,
            cold=cold,
            seconds=warm,
            requests=runs,
            records=parity,
            warm_median={k: median(v) for k, v in warm.items()},
            matched={k: sum(int(x["identical"]) for x in v) for k, v in parity.items()},
            boxes=audit.count,
            examples=audit.examples,
            cost=cost,
        ),
    )
    print(sha(TITLE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
