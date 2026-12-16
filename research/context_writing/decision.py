"""Join the predeclared quality and retention tests. Never modify deployed weights."""

import sys
from time import perf_counter
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.glyph_law import inputs as src
from . import grade as g, free, replies, retention, translation as t, reserve


RESULT = reserve.PUBLIC / "decision.json"


def report(path, pin, code):
    if not __debug__ or not pin or sha(path) != pin:
        raise ValueError("Authenticate each full evaluation independently")
    doc = read(path)
    if doc.get("code", doc.get("implementation")) != sha(code):
        raise ValueError("Assessment code mismatch")
    return doc


def decision(answers, groups, skills, number):
    checks = dict(
        free_answers=answers["primary"],
        retention=skills["context"]["passes"],
        qualified_fresh_count=number >= 224,
        **{k: d["context"]["passes"] for k, d in groups.items()},
    )
    eligible = all(checks.values())
    return dict(
        checks=checks,
        eligible=eligible,
        transfer=bool(answers["images"]),
        candidate="context" if eligible else "guided",
        deployment_changed=False,
    )


def main(free_pin, tasks_pin, scored, original, additional, fresh, retained):
    start = perf_counter()
    root = src.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError("No selection after opening the results")
    qa = report(g.RESULT, scored, g.__file__)
    assert qa["release"] == free_pin == sha(free.FREEZE)
    signed = read(free.FREEZE)
    captures = free.verify(signed)
    study, ledgers = replies.close(tasks_pin)
    assert study["binding"] == signed["binding"]["dependencies"]
    assert qa["records"] == 12288 and qa["documents"] == 512
    entries = list(load_rows(g.LEDGER, qa["ledger"]))
    assert len(entries) == qa["documents"]
    assert len({x["id"] for x in entries}) == len(entries)
    assert qa["all"] == g.summary(entries)
    assert qa["decision"] == g.verdict(qa["all"])
    assert qa["without_pretraining_matches"] == g.summary([r for r in entries if not r["overlap"]])
    census = reserve.approved(study["binding"]["panel"])["selection"]["selected"]
    translations = {}
    pins = dict(translations=original, additional=additional, fresh=fresh)
    for task, digest in pins.items():
        score = report(t.result(task), digest, t.__file__)
        assert score["source"] == tasks_pin and score["task"] == task
        n = {"translations": 512, "additional": 112, "fresh": census}[task]
        rows = list(load_rows(reserve.LOCAL / task / "grades.jsonl.gz", score["file"]))
        assert len(rows) == score["n"] == n * (2 if task == "fresh" else 4)
        repeat = t.estimates(rows, task=task, n=n)
        assert all(repeat[k] == score[k] for k in repeat)
        translations[task] = t.decision(score)
        assert translations[task] == score["decision"]
    other = report(retention.PUBLIC / "result.json", retained, retention.__file__)
    assert other["source"] == tasks_pin
    check = other["decision"]
    required = list(read(retention.earlier.RESULT)["decisions"]["shared"]["conditions"])
    assert len(required) == 14 and check == retention.gates(other["statistics"], required)
    answer = decision(qa["decision"], translations, check, census)
    hardware = {}
    for arm in replies.ARMS:
        x, y = captures[arm], ledgers[arm]
        inv = x["inventory"]
        assert inv["writer_weights"] == y["inventory"]["writer_weights"] == y["model"]
        assert inv["reader_weights"] == y["inventory"]["reader_weights"]
        assert inv == qa["models"][arm] and x["release"] == y["release"]
        assert inv["total"] == (21156826 if arm == "guided" else 21222362)
        hardware[arm] = dict(
            parameters=inv["total"],
            writer=inv["writer_weights"],
            reader=inv["reader_weights"],
            presented=free.COUNT,
            cost=x["cost"],
            joules=x["joules"],
            timing=x["timing"],
            continuation=arm != "guided",
        )
    cost = src.receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            protocol=reserve.PROTOCOL,
            trial=study["trial"],
            free=free_pin,
            tasks=tasks_pin,
            assessments=dict(answers=scored, retention=retained, **pins),
            qualification=census,
            free_comparisons=qa["decision"],
            skills=check,
            translation=translations,
            hardware=hardware,
            decision=answer,
            cost=cost,
            code=sha(__file__),
        ),
    )
    print("terminal", answer, sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
