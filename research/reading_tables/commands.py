"""Verify stream provenance, including refusals, through the installed command."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from radial.ilm.tokens import vocabulary
from research.field_batches import launch
from . import study as s
from .study import c


def build(folder, what):
    for page, cases in what:
        first, _, _ = cases[0]
        screen = page["screen"]
        f = folder / (screen + ".png")
        f.write_bytes(c.check(s.W / f.name, screen).read_bytes())
        start = dict(file=f.name)
        yield dict(mode="read", page=start), first, "page"
        for phrase, slot, prompt in cases:
            for src, out, role in [
                (start, phrase, "image"),
                (page["text"], slot, "typed"),
            ]:
                yield dict(mode="answer", page=src, question=prompt), out, role
        yield (
            dict(
                mode="answer",
                page=dict(tokens=list(vocabulary().encode(page["text"]))),
                question=dict(tokens=list(vocabulary().encode(page["request"]))),
            ),
            cases[0][1],
            "tokens",
        )


def batch(exe, samples):
    with TemporaryDirectory() as d:
        folder = Path(d)
        items = list(build(folder, samples))
        commands = []
        account = []
        for job, old, view in items:
            if view == "page":
                loaded = len(commands) + 1
            commands.append(job)
            account.append((old, view))
            if view == "image":
                commands.append(dict(job, page={"reply": loaded}))
                account.append((old, "stream"))
        manifest = folder / "list.jsonl"
        manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in commands)
        )
        budget, rows = launch.execute(
            exe,
            folder,
            ["--table", "--batch", "list.jsonl", "--out", "used"],
            None,
            [0, 3],
        )
        assert len(rows) == len(commands) and all(not x.get("error") for x in rows)
        checked = launch.read_results(folder / "used", commands, rows)
        detail = []
        for (target, view), material in zip(account, checked["items"], strict=True):
            trace = c.read(folder / "used" / material["folder"] / "trace.json")
            assert not trace["writer_loaded"] and trace["path"] == "table"
            h = material["components"]
            assert h["input"] == target["streams"]["input"]
            if view != "page":
                assert trace["status"] == target["trace"]["status"], (
                    view,
                    trace["status"],
                )
                assert trace["table"]["index"] == target["trace"]["table"]["index"]
                assert target["streams"] == h, (view, list(h), list(target["streams"]))
            detail.append(
                dict(
                    view=view,
                    status=trace["status"],
                    streams=h,
                    path=trace["path"],
                    types=trace["field_types"],
                )
            )
        print(
            "native batch",
            len(items),
            checked["packets"],
            checked["reused"],
            flush=True,
        )
        return dict(
            rows=len(commands),
            packets=checked["packets"],
            reused=checked["reused"],
            clock=budget,
            manifest=c.sha(manifest),
            details=detail,
        )


def single(exe, sample):
    page, outputs = sample
    expected = outputs[0][1]
    with TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "clipping.tsv").write_text(page["text"], encoding="utf-8-sig")
        wall, answers = launch.execute(
            exe,
            folder,
            [
                "--table",
                "--file",
                "clipping.tsv",
                "--question",
                page["request"],
                "--out",
                "result",
            ],
            None,
            [0, 3],
        )
        assert len(answers) == 1
        trace = answers[0]["trace"]
        assert (
            trace["status"] == expected["trace"]["status"]
            and not trace["writer_loaded"]
        )
        hashes = {
            key: launch.check_record(folder / "result" / key)
            for key in expected["streams"]
        }
        assert hashes == expected["streams"]
        return dict(phase=wall, streams=hashes, status=trace["status"])
