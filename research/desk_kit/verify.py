"""Exercise the installed CLI from outside its source tree. Never send answer keys to it."""

from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.reading_kit import start
from research.visual_study.browser import DOC, QUESTION
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change.paths import read, save
from .install import ROOT, FOLDER

FIXTURE = "3fbcc9e75b806ea31d0ba0e5d7f04e98de1e1080f6f535df3f89c05086df9a84"
REJECT = r"""
from pathlib import Path
import os,sys,runpy,json,resource
home=Path(sys.argv[1])
kit=Path(sys.argv[2])
def check(event,keys):
    if event=="open" and isinstance(keys[0],(bytes,str)):
        f=Path(os.path.abspath(os.fsdecode(keys[0])))
        if f.is_relative_to(home) and not f.is_relative_to(kit):
            raise RuntimeError("Unexpected dependency on training checkout "+str(f.relative_to(home)))
    if event=="socket.connect" and isinstance(keys[1],tuple):
        raise RuntimeError("Expected offline inference")
sys.addaudithook(check)
sys.argv=sys.argv[2:]
runpy.run_path(str(kit),run_name="__main__")
modules=0
for k,obj in list(sys.modules.items()):
    if k.split(".")[0] in {"radial","equisymbol"}:
        member=Path(obj.__file__).resolve().relative_to(kit)
        modules+=1
assert modules and not sys.modules["torch"].cuda.is_initialized()
print(json.dumps(dict(modules=modules, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
"""


def child(cwd, args):
    t = perf_counter()
    p = subprocess.run(
        [sys.executable, "-B", *map(str, args)],
        cwd=cwd,
        env={
            **os.environ,
            "PYTHONPATH": "",
            "CUDA_VISIBLE_DEVICES": "",
            "TOKENIZERS_PARALLELISM": "false",
        },
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=125,
    )
    return p.stdout, perf_counter() - t


def exercise(kit, pin, path):
    t = perf_counter()
    cg = bounds(4, False)
    kit = Path(kit).resolve(strict=True)
    assert not Path(path).exists()
    cfg, _ = start.verify(kit, pin)
    assert cfg["arm"] == "bound" and cfg["desk"]["cpu"]
    fixture = read(ROOT / FOLDER / "visual-phrases/study/streams/examples.json", FIXTURE)["streams"]
    echoes = []
    checked = []
    with TemporaryDirectory() as directory:
        work = Path(directory)
        assert not work.is_relative_to(ROOT)
        blob, elapsed = child(work, [kit, "check", pin])
        book = json.loads(blob)
        assert book["files"] == len(cfg["members"])

        def run(tag, op, *args):
            print("checking", tag, flush=True)
            blob, wall = child(work, ["-c", REJECT, ROOT, kit, op, *args, "--output", tag])
            row, stats = map(json.loads, blob.splitlines()[-2:])
            folder = work / tag
            response = json.loads((folder / "result.json").read_bytes())
            assert row["result"] == str(folder / "result.json") and response["release"] == pin
            assert response["source"]["status"] == row["status"] == "ok"
            assert len(response["answers"]) == len(row["answers"]) > 0
            n = frames = 0
            for field in [response.get("initial", {}), response["source"], *response["answers"]]:
                for item in field.get("streams", {}).values():
                    assert start.digest(folder / item["packet"]) == item["sha256"]
                    for png in item["frames"]:
                        assert start.digest(folder / png["name"]) == png["sha256"]
                        frames += 1
                    n += 1
            echoes.append(
                dict(
                    task=tag,
                    op=op,
                    wall=wall,
                    streams=n,
                    frames=frames,
                    output_sha256=start.digest(folder / "result.json"),
                    stops=[r.get("stop") for r in response["answers"]],
                    parameters=response["model"]["parameters"],
                    **stats,
                )
            )
            return response

        def match(view, key, name):
            field = view["streams"][key]
            ref = fixture[name]
            assert (
                field["sha256"] == ref["sha256"]
                and field["fingerprint"] == ref["fingerprint"]
                and field["order"] == ref["ordered"]
            )
            assert field["text"] == ref["text"] and field["count"] == ref["marks"]
            checked.append(name)

        q = "Who wore a coat?"
        image = kit / "examples/print.png"
        edit = "2=@" + str(kit / "examples/mark.png")
        test = run(
            "print", "find", "--image", image, "--question", q, "--question", "What color was the coat?"
        )
        answer, other = test["answers"]
        assert other["status"] == "ok" and other["streams"]["answer"]["text"] == "red"
        match(test["source"], "observed", "original")
        match(test["source"], "page", "working")
        match(answer, "answer", "answer")
        match(answer, "evidence", "evidence")
        alt = run("edit", "find", "--image", image, "--question", q, "--replace", edit)
        match(alt["source"], "observed", "original")
        match(alt["source"], "page", "marked")
        reply = alt["answers"][0]
        match(reply, "answer", "selection")
        match(reply, "evidence", "source_cut")
        for a in (answer, reply):
            assert a["stop"] == "interval" and [a["start"], a["end"]] == [0, 9]
        reused = run(
            "reopen",
            "find",
            "--packet",
            "edit/q1-answer.eqg",
            "--question-packet",
            "print/q1-question.eqg",
        )
        match(reused["source"], "page", "selection")
        assert (
            reused["answers"][0]["streams"]["question"]["sha256"]
            == answer["streams"]["question"]["sha256"]
        )
        zh = run("chinese", "find", "--text", DOC, "--question", QUESTION)
        match(zh["answers"][0], "answer", "han")
        assert zh["answers"][0]["stop"] == "interval"
        visit = None
        if cfg["desk"]["catalogue"]:
            title = "What is the origin of the word water?"
            looked = run("lookup", "find", "--lookup", "--question", title)
            study = looked["answers"][0]
            source = looked["source"]["streams"]
            assert source["title"]["text"] == "water" and source["page"]["count"] > 960
            if cfg["desk"]["long"]:
                assert (
                    study["status"] == "ok"
                    and study["method"] == cfg["desk"]["method"]
                    and len(study["windows"]) >= 2
                )
            else:
                assert study["status"] == "field_limit"
            visit = dict(
                size=source["page"]["count"],
                title="water",
                method=study.get("method"),
                windows=study.get("windows"),
                result=study["status"],
            )
            if cfg["desk"]["writer"]:
                mixed = run("compose", "compose", "--lookup", "--question", title)
                assert mixed["source"]["streams"]["page"]["sha256"] == source["page"]["sha256"]
                assert mixed["answers"][0]["stop"] and mixed["answers"][0]["steps"]
        size = sum(x["bytes"] for x in cfg["members"].values()) + (kit / start.INDEX).stat().st_size
        assert start.verify(kit, pin)[1] == pin
        result = dict(
            inventory=book,
            total_bytes=size,
            check_seconds=elapsed,
            fixture=FIXTURE,
            matched=checked,
            calls=echoes,
            book=visit,
            code=start.digest(__file__),
            cost=receipt(cg, t),
        )
        save(path, result)
        print("completed", size, len(checked), len(echoes), start.digest(path), flush=True)


if __name__ == "__main__":
    exercise(*sys.argv[1:])
