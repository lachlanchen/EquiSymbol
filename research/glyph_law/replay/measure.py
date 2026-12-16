"""Meter individual complete calls and preserve their returned marks before comparison."""

from dataclasses import asdict, dataclass
from itertools import islice
import sys
from time import perf_counter

import torch

from equisymbol.rapid import RapidWriter
from research.glyph_law import emit as base
from research.glyph_law.student import emit as small
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import write, sha

PROTOCOL = "c5b648d2c8bb04cb76e94991ea2ea97f46ff64153ab3c14a21fcb0b8df284262"
PUBLIC = base.src.PUBLIC / "replay"
LOCAL = base.src.LOCAL / "replay"
ARMS = ("shared", "solo", "guided")
ORDER = ("ordinary", "replay", "replay", "ordinary", "ordinary", "replay")
CHECKED = (
    "equisymbol/rapid.py",
    "research/glyph_law/replay/measure.py",
    "research/glyph_law/replay/recount.py",
    "radial/stream_visible_reply.py",
    "radial/stream_visible_steps.py",
    "radial/stream_written_page.py",
    "radial/stream_written_log.py",
    "radial/glyph_law.py",
    "research/glyph_law/emit.py",
    "research/glyph_law/student/emit.py",
    "research/emit_stream_written_answers.py",
    "research/emit_ilm_external.py",
    "research/train_stream_corpus.py",
    "research/stream_runtime.py",
)
pen = base.old.pen
record = base.old.record


@dataclass(frozen=True)
class Case:
    corpus: str
    family: str
    question: base.old.plan.Question
    batch: pen.Answer

    def address(self):
        q = self.question
        return dict(
            corpus=self.corpus,
            family=self.family,
            uid=q.uid,
            source=record.original(q.page),
            length=q.length,
            limit=q.limit,
        )


def conditions(arm, first, second):
    if not __debug__ or arm not in ARMS or PROTOCOL != sha(PUBLIC / "protocol.md"):
        raise ValueError("Invalid replay registration")
    check = base.check if arm == "shared" else small.check
    prompts, res = check("translations", first)
    registry, holds = check("retention", second)
    tr, ret = res[arm], holds[arm]
    assert tr["release"] == ret["release"] and tr["model"] == ret["model"]
    assert tr["parameters"] == ret["parameters"]
    if arm == "shared":
        assert tr["release"] == small.engine.small.TEACHER
    binding = dict(
        protocol=PROTOCOL,
        translations=first,
        retention=second,
        arm=arm,
        release=tr["release"],
        model=tr["model"],
        parameters=tr["parameters"],
        code={k: sha(k) for k in CHECKED},
    )
    return binding, prompts["translations"], registry, tr, ret


def load(task, suite, report):
    return load_rows(base.raw(task, report["arm"], suite), report["outputs"][suite]["file"])


def roster(arm, trans, retention):
    binding, prompts, registry, tr, ret = conditions(arm, trans, retention)
    assert len(prompts) == 2048 and base.reserve.base.CORPORA == ("opus", "flores")
    rows = []
    for i, (req, r) in enumerate(zip(prompts, load("translations", "translations", tr), strict=True)):
        if i % 1024 >= 32:
            continue
        q = base.external.page(req)
        assert r["id"] == q.uid and q.limit == 192
        corpus = base.reserve.base.CORPORA[i // 1024]
        rows.append(Case(corpus, str((i % 1024) // 2), q, record.read(q.page, r["reply"])))
    src = base.old.plan.Sources()
    verified = base.old.sweep.verify(
        "transfer", src.cases("transfer", base.old.sweep.TRANSFER), registry
    )
    for q, r in islice(zip(verified, load("retention", "transfer", ret), strict=True), 16):
        rank, _, _, erase = q.uid.split("/")
        assert q.uid == r["uid"] and q.limit == 48
        if erase == "0":
            rows.append(Case("transfer", rank, q, record.read(q.page, r["call"])))
    assert len(rows) == 72 and len({c.question.uid for c in rows}) == 72
    return binding, rows


def one(w, q, **opts):
    if isinstance(w, RapidWriter):
        return w.measured(q.page, **opts)
    return w.write(q.page, **opts), None


def shape(rows):
    source = max(r.question.length for r in rows)
    return (source + 3) // 4 * 4, max(r.question.limit for r in rows)


def run(w, case, *, prefix=()):
    q = case.question
    torch.cuda.synchronize()
    now = perf_counter()
    answer, counts = one(w, q, maximum=q.limit - len(prefix), width=4096, prefix=prefix)
    torch.cuda.synchronize()
    return answer, counts, perf_counter() - now


def packet(index, i, q, output):
    a, c, t = output
    log = record.write(q.page, a)
    assert record.read(q.page, log) == a
    return dict(order=index, i=i, uid=q.uid, seconds=t, counts=asdict(c) if c else None, reply=log)


def measure(arm, trans, retention):
    started = perf_counter()
    root = LOCAL / arm
    report = PUBLIC / arm / "meter.json"
    if root.exists() or report.exists():
        raise FileExistsError(root)
    base.src.bounds(16, True)
    binding, rows = roster(arm, trans, retention)
    source, steps = shape(rows)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with base.old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = base.old.energy(owner.gpus)
        now = perf_counter()
        p, counts = small.restore(arm, binding["release"], owner.device)
        assert binding["parameters"] == counts
        ordinary = p.writer
        torch.cuda.synchronize()
        restored = perf_counter() - now
        now = perf_counter()
        graph = RapidWriter(ordinary, source, steps)
        torch.cuda.synchronize()
        captured = perf_counter() - now
        routes = dict(ordinary=ordinary, replay=graph)
        warm = [run(w, rows[0]) for w in routes.values()]
        passes = []
        calls = []
        for n, route in enumerate(ORDER):
            torch.cuda.synchronize()
            before = base.old.energy(owner.gpus)
            replies = [run(routes[route], s) for s in rows]
            after = base.old.energy(owner.gpus)
            total = sum(reply[-1] for reply in replies)
            passes.append(
                dict(
                    route=route,
                    start=before,
                    end=after,
                    seconds=total,
                    board_joules=base.fit.joules(before, after),
                )
            )
            print(n, route, round(total, 5), flush=True)
            calls.append(replies)
        # Exercise re-entry on the first complete mark-bearing prefix.
        test = None
        for i, (answer, _, _) in enumerate(calls[0]):
            if answer.parts:
                prefix = answer.parts[: min(4, len(answer.parts))]
                again = [run(w, rows[i], prefix=prefix) for w in routes.values()]
                test = dict(
                    index=i,
                    used=len(prefix),
                    responses=[packet(-2, i, rows[i].question, z) for z in again],
                )
                break
        last = base.old.energy(owner.gpus)
        if test is not None:
            test = save_rows(root / "prefix.jsonl.gz", [test])
        records = save_rows(
            root / "replies.jsonl.gz",
            (
                packet(n, i, rows[i].question, z)
                for n, seq in enumerate(calls)
                for i, z in enumerate(seq)
            ),
        )
        prime = save_rows(root / "warm.jsonl.gz", (packet(-1, 0, rows[0].question, z) for z in warm))
        cost = base.old.resources(started)
        base.limits(cost)
        assert all(sha(p) == s for p, s in binding["code"].items())
        write(
            report,
            dict(
                binding=binding,
                workload=[c.address() for c in rows],
                source_capacity=source,
                decisions=steps,
                restore=restored,
                capture=captured,
                warm=prime,
                passes=passes,
                records=records,
                prefix=test,
                start=first,
                end=last,
                board_joules=base.fit.joules(first, last),
                cost=cost,
                torch=torch.__version__,
                cuda=torch.version.cuda,
            ),
        )
    print("terminal", sha(report), flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
