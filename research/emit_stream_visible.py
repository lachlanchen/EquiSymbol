"""Single-request comparison. No answer or language score enters this program."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import sys
import torch
import numpy as np

from radial.stream_visible_decode import Writer, original_at
from radial.stream_exchange import loads
from research import check_stream_dialogue_single as previous
from research import check_stream_visible_law as checks
from research.stream_legend import ROOT, read, write, sha
from research.stream_exam_kit import save_rows, load_rows

PRIVATE = ROOT / "visible-law"
PUBLIC = checks.FOLDER
EARLIER = previous.PUBLIC / "result.json"
POLICIES = ("ordinary", "path", "mass")
ARMS = ("native", "small")
RESULT = PUBLIC / "result.json"
RECEIPT = "e188dfe76f7e6a91b5fac64c90393218cb9a455b09bdaff4d09ed8abbe9641ba"
INPUTS = previous.grade.sheets.FOLDER
ITEMS = [
    "research/emit_stream_visible.py",
    "tests/test_stream_visible_decode.py",
    "research/check_stream_visible_replies.py",
    "research/audit_stream_dialogue.py",
    "research/check_stream_dialogue_single.py",
    "research/grade_stream_dialogue.py",
]
ITEMS += [
    "radial/stream_" + k + ".py"
    for k in (
        "visible_decode",
        "dialogue_room",
        "illustrated_writer",
        "interleaved",
        "foreign",
        "foreign_decode",
        "mix_decode",
        "exchange",
        "raster",
        "dialogue_binding",
    )
]


def pins():
    if not __debug__ or sha(checks.REPORT) != RECEIPT:
        raise ValueError("Require the completed index and active integrity checks")
    signed = read(checks.REPORT)["bindings"]
    assert all(sha(path) == val for path, val in signed.items())
    return {str(k): sha(k) for k in [*ITEMS, checks.REPORT]}


def confirm(stability):
    if not stability or sha(EARLIER) != stability:
        raise ValueError("Complete and independently bind the earlier evaluations")
    old = read(EARLIER)
    questions, roster, weights = previous.open_primary(old["primary"])
    for name in previous.MODES:
        receipt, place = previous.files(name)
        assert sha(receipt) == old["bindings"][name] and read(receipt)["training"] == weights[name]
        assert sha(place / "replies.jsonl.gz") == read(receipt)["outputs"]
    return questions, roster, weights


def rows(k):
    return [*POLICIES[k % 3 :], *POLICIES[: k % 3]] + (["edit"] if k == 0 else [])


def files(arm):
    if arm not in ARMS:
        raise ValueError("Unknown model")
    return PUBLIC / (arm + ".json"), PRIVATE / arm


def save_physical(folder, name, result, wire):
    pages = []
    for j, p in enumerate(result.physical().pages(), 1):
        k = folder / (name + f"-{j}.png")
        k.write_bytes(p)
        pages.append(dict(path=k.name, sha=sha(k)))
    k = folder / (name + ".eqg")
    k.write_bytes(wire)
    return dict(visible=pages, packet=k.name, sha=sha(k))


def generate(mode, stability):
    start = time.perf_counter()
    path, store = files(mode)
    if path.exists() or store.exists():
        raise FileExistsError(path)
    static = pins()
    questions, roster, weights = confirm(stability)
    previous.driver.lookup.gpu()
    fit = previous.driver.lookup.CHOICE if mode == "native" else weights[mode]
    now = time.perf_counter()
    w = Writer.load(mode, fit, "cuda")
    torch.cuda.synchronize()
    restore = time.perf_counter() - now
    data = []
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        folder = Path(tmp)
        try:
            for i, q in enumerate(questions[:32]):
                rec = roster[3 * i]
                assert rec["example"] == i and rec["layout"] == "intact" and q["index"] == i // 4
                page = (INPUTS / rec["article"]).read_bytes()
                prompt = (INPUTS / rec["packet"]).read_bytes()
                for policy in rows(i):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    x = w.joint.read(loads(page, w.joint)).cells
                    query = w.joint.read(loads(prompt, w.joint)).cells
                    visit = None
                    if policy == "edit":
                        g = loads(page, w.joint).bank.cells[-1]
                        visit = original_at(0, g)
                    answer = w.render(
                        x, query, limit=256, policy=policy if visit is None else "path", visit=visit
                    )
                    torch.cuda.synchronize()
                    duration = time.perf_counter() - t
                    assert [g.digest for g in answer.source.cells] == rec["bank"]
                    assert list(answer.prompt) == rec["native" if mode == "native" else "direct"]
                    scores = answer.result
                    assert len(answer.ink) == (0 if policy == "ordinary" else len(scores.actions))
                    saved = previous.exported(w.joint, answer.source, answer)
                    info = save_physical(folder, f"{i:02}-{policy}", answer, saved)
                    data.append(
                        dict(
                            i=i,
                            policy=policy,
                            question=q["sha"],
                            article=rec["article"],
                            wall=duration,
                            stop=scores.stop,
                            actions=scores.actions,
                            visual=answer.visual.fingerprint,
                            copies=scores.addresses,
                            trace=answer.certificate(),
                            files=info,
                        )
                    )
                if (i + 1) % 4 == 0:
                    print(mode, i + 1, round(time.perf_counter() - start, 2), flush=True)
            assert pins() == static
        finally:
            w.agent.close()
        ledger = save_rows(folder / "replies.jsonl.gz", data)
        assert len(data) == 97
        result = dict(
            arm=mode,
            fit=fit,
            stability=stability,
            bindings=static,
            ledger=ledger,
            method="single greedy and one indicated physical intervention",
            decisions=len(data),
            restore_index_and_network_s=restore,
            device=str(torch.cuda.get_device_name()),
            seconds_by_method={
                k: float(np.sum([r["wall"] for r in data if r["policy"] == k]))
                for k in [*POLICIES, "edit"]
            },
            resources=previous.driver.lookup.end_cost(start),
        )
        folder.rename(store)
    write(path, result)
    print("closed", mode, sha(path), result["resources"], flush=True)


def closed(mode, expected, stability):
    src, root = files(mode)
    if not expected or sha(src) != expected:
        raise ValueError("Incomplete run")
    manifest = read(src)
    assert (
        manifest["arm"] == mode and manifest["bindings"] == pins() and manifest["stability"] == stability
    )
    result = list(load_rows(root / "replies.jsonl.gz", manifest["ledger"]))
    assert [(r["i"], r["policy"]) for r in result] == [(j, k) for j in range(32) for k in rows(j)]
    for r in result:
        fileset = r["files"]
        for k, v in [
            (fileset["packet"], fileset["sha"]),
            *((p["path"], p["sha"]) for p in fileset["visible"]),
        ]:
            assert k == Path(k).name and sha(root / k) == v
    return manifest, result


if __name__ == "__main__":
    generate(*sys.argv[1:])
