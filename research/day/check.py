"""Recount stopped turns, restore visible replies from their binary glyph packets and check the bootstrap."""

import base64
from collections import defaultdict
import hashlib
from io import BytesIO
import sys

import numpy as np
from PIL import Image
from . import study as s, grade, tasks
from .study import c
from equisymbol.reading_switch import observe, spelling
from equisymbol.visual_dialogue import print_run


def check_packet(z, x):
    stream = base64.b64decode(z["eqg"], validate=True)
    assert hashlib.sha256(stream).hexdigest() == x["sha"]
    ink = observe(stream).marks
    assert ink.ink.fingerprint == x["pixels"] and len(ink.ink) == x["marks"]
    if z["png"]:
        payload = base64.b64decode(z["png"], validate=True)
        im, cells = print_run.proof(ink.ink)
        with Image.open(BytesIO(payload)) as file:
            assert (
                im.size == file.size
                and im.convert("RGBA").tobytes() == file.convert("RGBA").tobytes()
            )
        assert z["sha"] == c.digest(payload) and list(map(list, cells)) == list(
            map(list, z["cells"])
        )
    return spelling(ink)


def recount(rows, expected):
    table = {}
    groups = {name: k for name, _, k in s.office()}
    for item in rows:
        key = item["set"], item["name"], item["turn"]
        assert key not in table
        reply = item["reading"]["reply"]
        assert item["wall"] > 0 and item["duration_ms"] > 0
        assert set(item["images"]) == {k for k in ("original", "answer") if reply[k]}
        for label, pack in item["images"].items():
            text = check_packet(pack, reply[label])
            if label == "answer":
                assert reply["text"] == text
        if reply["answer"] is None:
            assert reply["text"] is None
        if item["model"] != "native":
            assert (reply["ids"][-1] in (151645, 151643)) == (reply["stop"] == "eos")
        table[key] = reply
    assert len(table) == 152
    programs, official = grade.controls()
    integer = []
    rules = []
    grades = []
    for v in expected["instructions"]:
        key = str(v["key"])
        prompt = programs[key]
        reply = table["instruction", key, 0]
        mapping = {prompt.prompt: reply["text"] or ""}
        checks = official.test_instruction_following_strict(prompt, mapping)
        easy = official.test_instruction_following_loose(prompt, mapping)
        assert list(checks.follow_instruction_list) == v["instructions"]
        assert v["strict"] == all(checks.follow_instruction_list) and v["loose"] == all(
            easy.follow_instruction_list
        )
        assert v["stopped"] == (reply["stop"] == "eos")
        rules.extend(checks.follow_instruction_list)
        score = int(v["stopped"] and all(checks.follow_instruction_list))
        assert score == v["accepted"]
        integer.append(score)
        grades.append(v["key"])
    assert len(integer) == len(set(grades)) == 95
    assert sum(integer) == expected["counts"]["accepted"]
    assert (
        len(rules) == expected["counts"]["rules"]
        and sum(rules) == expected["counts"]["followed"]
    )
    ports = defaultdict(int)
    for screen in expected["screens"]:
        name = screen["name"]
        kind = screen["set"]
        obs = table[kind, name, 0]
        label = groups[name]["expected"]
        assert screen["answer"] == obs["text"] and screen["expected"] == label
        hit = obs["text"] == label and obs["stop"] in ("complete", "eos")
        assert hit == screen["accepted"]
        ports[kind] += hit
    n = 0
    for x in expected["threads"]:
        marks = []
        for j, stage in enumerate(groups[x["name"]]):
            value = table["office", x["name"], j]
            answer = value["text"]
            assert answer == x["turns"][j]["answer"]
            ok = (
                all(tasks.test_reply(x["name"], j, answer or "", stage))
                and value["stop"] == "eos"
            )
            assert x["turns"][j]["accepted"] == ok
            marks.append(ok)
        assert all(marks) == x["accepted"]
        n += all(marks)
    assert n == expected["counts"]["office"]
    assert (
        ports["lines"] == expected["counts"]["lines"]
        and ports["page"] == expected["counts"]["page"]
    )
    return np.array(integer), dict(
        **ports,
        office=n,
        strict_stopped=sum(integer),
        glyphs=sum(x["answer"]["marks"] if x["answer"] else 0 for x in table.values()),
    )


def main(pin):
    t, b = s.begin("check", s.file("result"), s.ROOT / "check.py")
    report = s.read("result", pin)
    both, _ = grade.chains(report["seal"])
    a, big = [recount(both[k], report["systems"][k]) for k in ("2b", "8b")]
    d = big[0] - a[0]
    rand = np.random.default_rng(20261231)
    draws = rand.choice(d, size=(10000, 95), replace=True).sum(axis=1)
    limits = np.percentile(draws, [2.5, 97.5]) / 95
    assert np.allclose(limits, report["difference"]["limits"], rtol=0, atol=1e-14)
    assert np.isclose(d.sum() / 95, report["difference"]["mean"])
    delta = {k: big[1][k] - a[1][k] for k in a[1]}
    yes = (
        delta["page"] >= -1
        and delta["office"] >= -1
        and delta["strict_stopped"] >= -1
        and (delta["strict_stopped"] >= 4 or delta["office"] >= 2)
    )
    assert ("8b" if yes else "2b") == report["provisional"]
    s.end(
        "check",
        t,
        b,
        result=pin,
        small=a[1],
        large=big[1],
        returns=304,
        draws=10000,
        limits=limits.tolist(),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
