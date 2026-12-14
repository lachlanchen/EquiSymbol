"""Compare the physical and interpreted histories of already completed translations."""

from collections import Counter, defaultdict
from statistics import mean, median
from pathlib import Path
from time import perf_counter
import sys

from research import read_stream_written_answers as release
from research import score_stream_written_answers as exam
from research.native_transfer import chrf
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

DIR = Path("evidence/stream-v1/page-encoder/writing/drift/")
DETAILED = Path(".local/stream-v1/page-encoder/writing/drift/rows.jsonl.gz")
PROTOCOL = "35f6f52787d825a7460bcb5b7d599bb5952f79353467bdc2eb58ba4373018b3f"
PREDICT = "d375cfbe79af1487741b751b96b61147aadc6c806d31cf3042878e67905d270e"
SEALED = "58d6965b19e6f3ff994c6f29eb1d6e82b7286815e546cc4f22781047d220ad31"
PRIOR = "32529e842ca5fb9e8f49a617c58fb7e4281fa1ed74dc9f42205078997afc923a"
SEED = 8123240
SIZES = (24, 48, 96)
OUTPUT = DIR / "result.json"
CODE = (
    "research/check_stream_translation_drift.py",
    "research/read_stream_written_answers.py",
    "research/score_stream_written_answers.py",
    "research/grade_stream_replies.py",
    "research/native_transfer.py",
    "radial/stream_written_log.py",
)


def diversity(seq):
    if len(seq) < 4:
        return None
    seen = {seq[i : i + 4] for i in range(len(seq) - 3)}
    return len(seen) / (len(seq) - 3)


def runs(seq):
    """Earliest detection end, shortest simultaneous period, and final run flag.

    At an end index t, a period d needs max(16,4d)-d matching
    indices in a row. Matches can overlap. A run can stop before EOS.
    """
    seq = tuple(seq)
    n = len(seq)
    streak = [0] * 17
    start = end = length = None
    varied = False
    last = False
    for i, s in enumerate(seq):
        last = False
        for d in range(1, min(16, i) + 1):
            streak[d] = streak[d] + 1 if s == seq[i - d] else 0
            if streak[d] >= max(16, 4 * d) - d:
                last = True
                varied |= len(set(seq[i + 1 - d : i + 1])) > 1
                if end is None:
                    end = i + 1
                    start = end - max(16, 4 * d)
                    length = d
    return dict(
        cells=n,
        first=end,
        period=length,
        begin=start,
        varied=varied,
        after=(n - end) / n if end else 0.0,
        suffix=last,
        front=diversity(seq[:48]) if n >= 96 else None,
        back=diversity(seq[-48:]) if n >= 96 else None,
    )


def report(samples):
    long = [r for r in samples if r["cells"] >= 96]

    def avg(field):
        return mean(r[field] for r in long) if long else None

    return dict(
        n=len(samples),
        mean=mean(r["cells"] for r in samples),
        median=median(r["cells"] for r in samples),
        longest=max(r["cells"] for r in samples),
        detected=sum(r["first"] is not None for r in samples),
        periods=dict(Counter(str(r["period"]) for r in samples if r["first"] is not None)),
        varied=sum(r["varied"] for r in samples),
        after=mean(r["after"] for r in samples),
        suffix=sum(r["suffix"] for r in samples),
        length96=len(long),
        front=avg("front"),
        back=avg("back"),
    )


def histories(a, ink, reference, donor, native):
    raw = a["raw"]
    patterns = {
        k: runs(v) for k, v in dict(text=raw, image=ink, reference=reference, assistant=native).items()
    }
    assert len(raw) == len(ink) == a["cells"]
    cuts = {
        "whole": None,
        **{str(k): k for k in SIZES},
        "detected": (patterns["text"]["first"] - 1) if patterns["text"]["first"] else None,
        "oracle": len(reference),
    }
    metrics = {}
    for k, j in cuts.items():
        prefix = raw[:j].strip()
        metrics[k] = dict(length=len(prefix), hit=chrf(prefix, reference), exchange=chrf(prefix, donor))
    return dict(patterns=patterns, scores=metrics)


def rows():
    receipt, registry = release.authenticated(SEALED)
    assert receipt["bindings"]["predictions"] == PREDICT and sha(exam.RESULT) == PRIOR
    records = read(exam.RESULT)
    previous = {
        r["id"]: r for r in load_rows(exam.LEDGER, records["ledger"]) if r["task"] == "translate"
    }
    header, stock, _ = exam.controls()
    translated = exam.old.labels(header)["translate"]
    source = release.plan.Sources()
    groups = defaultdict(list)
    for p in translated:
        groups[p["language"] + "/" + p["origin"]].append(p)
    assert len(groups) == 4 and all(len(g) == 64 for g in groups.values())
    q_by_id = {p["id"]: p for p in release.plan.exam_rows() if p["task"] == "translate"}
    pictures = {}
    for item, line in zip(
        release.raw.saved("exam", registry), release.responses("exam", receipt, registry), strict=True
    ):
        uid = item["uid"]
        assert line["uid"] == uid
        if uid not in q_by_id:
            continue
        q = release.plan.page_for(uid, 192, source.paper(q_by_id[uid]["text"]))
        ans = release.recover(q, item["call"])
        assert uid not in pictures and ans is not None and item["continuation"] is None
        a = line["answer"]
        cells = ans.cells
        assert a["hash"] == previous[uid]["bytes"] == cells.fingerprint
        assert a["stop"] == ans.stop and a["actions"] == len(ans.decisions.events)
        ink = tuple((g.width, g.height, g.rgba) for g in cells.cells)
        pictures[uid] = line, ink
    assert len(pictures) == len(previous) == 256
    for tag, items in groups.items():
        for i, p in enumerate(items):
            uid = p["id"]
            ref = p["answers"][0]
            other = items[(i + 1) % len(items)]["answers"][0]
            line, ink = pictures.pop(uid)
            a = line["answer"]
            original = previous.pop(uid)
            prior = stock["translate"][uid]
            assert original["tag"] == tag and original["unit"] == p["unit"]
            assert original["grades"]["prior"] == exam.grades(p, prior, other)
            assert original["grades"]["writer"] == exam.grades(p, exam.converted(line), other)
            stats = histories(a, ink, ref, other, prior["text"])
            inside = stats["scores"]["whole"]
            for k, w in (("hit", "chrf"), ("exchange", "wrong")):
                assert abs(inside[k] - original["grades"]["writer"][w]) < 1e-12
            assert len(a["confidence"]) == a["emissions"] and a["low"] == sum(
                z[1] < 0.8 for z in a["confidence"]
            )
            yield dict(
                uid=uid,
                unit=p["unit"],
                tag=tag,
                ended=original["grades"]["writer"]["eos"],
                native_ended=original["grades"]["prior"]["eos"],
                actual=a["stop"],
                actions=a["actions"],
                drawn=a["emissions"],
                other=a["actions"] - a["emissions"],
                low=a["low"],
                **stats,
            )
    assert not pictures and not previous


def summarize(records):
    units = [r["unit"] for r in records]

    def interval(a, b):
        return exam.interval(units, a, b, seed=SEED)

    def values(c, k):
        return [r["scores"][c][k] for r in records]

    pre = {}
    for cut in records[0]["scores"]:
        hits = values(cut, "hit")
        exchange = values(cut, "exchange")
        pre[cut] = dict(
            rate=mean(hits),
            other=mean(exchange),
            median_width=median(values(cut, "length")),
            correct_source=interval(hits, exchange),
            over_whole=interval(hits, values("whole", "hit")),
        )
    repetition = {
        name: report([r["patterns"][name] for r in records]) for name in records[0]["patterns"]
    }
    counts = {
        k: sum(r[k] for r in records)
        for k in ("ended", "native_ended", "actions", "drawn", "low", "other")
    }
    longer = sum(r["patterns"]["image"]["cells"] > r["patterns"]["reference"]["cells"] for r in records)
    return dict(
        n=len(records),
        stops=dict(Counter(r["actual"] for r in records)),
        longer=longer,
        totals=counts,
        repetition=repetition,
        prefixes=pre,
    )


def main(pin):
    begin = perf_counter()
    root = cpu()
    if (
        not __debug__
        or pin != PROTOCOL
        or sha(DIR / "protocol.md") != pin
        or OUTPUT.exists()
        or DETAILED.exists()
    ):
        raise ValueError("Require one new accounting of all archived translations")
    cases = list(rows())
    assert len(cases) == len(set(r["uid"] for r in cases)) == 256 and sum(r["ended"] for r in cases) == 2
    groups = sorted({r["tag"] for r in cases})
    table = {g: summarize([r for r in cases if r["tag"] == g]) for g in groups}
    aggregate = summarize(cases)
    pins = {p: sha(p) for p in CODE}
    expense = receipt(root, begin)
    assert not expense["swap_bytes"] and expense["seconds"] < 1200
    write(
        OUTPUT,
        dict(
            protocol=pin,
            images=PREDICT,
            names=SEALED,
            original=PRIOR,
            seed=SEED,
            draws=10000,
            groups=table,
            combined=aggregate,
            cost=expense,
            code=pins,
            ledger=save_rows(DETAILED, cases),
        ),
    )
    print(sha(OUTPUT), aggregate["totals"], expense)


if __name__ == "__main__":
    main(*sys.argv[1:])
