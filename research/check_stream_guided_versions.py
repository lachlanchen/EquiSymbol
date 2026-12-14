"""Change only the loaded edition and examine every browser discrepancy on the archived questions."""

from __future__ import annotations
from hashlib import sha256
import sys
from time import perf_counter
import torch
from radial.stream_desk_precision import Checked
from radial.stream_excerpt_reader import NATIVE, ASSISTANT
from radial.stream_guided_desk import Reader, LEARNED, verify
from radial.stream_reading_room import ReadingRoom
from radial.stream_reference import report
from radial.stream_unified import Model
from radial.stream_exchange import dumps
from research import check_stream_guided_desk as live
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows

ROOM = "808302224d63ffb831cd6736480e17386fb2a16e4219f71e75a48f35f9ef80c1"
SCRIPT = "research/check_stream_guided_versions.py"
OUT = live.OUT.with_name("versions.json")


def invoke(agent, editor, question, edition):
    agent.model.shelf = edition
    r = editor.answer(question)
    trace = report(r, detail=True)
    answer = sha256(dumps(agent.joint.encode(r.visual))).hexdigest()
    marks = [x["image"] for x in trace["illustrations"]]
    return trace, dict(
        actions=[s["action"] for s in trace["steps"]],
        title=trace["head"],
        key=trace["key"],
        stage=[q["stage"] for q in trace["illustrations"]],
        record=sha256(r.visit.page.text().encode()).hexdigest() if r.visit.page else None,
        images=marks,
        packet=answer,
        stop=r.answer.result.stop,
        selected=trace["dispatch"]["selected"],
        raw=r.answer.result.raw,
    )


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or sha(live.OUT) != pin or OUT.exists():
        raise ValueError("Supply the first complete browser receipt")
    torch.set_num_threads(1)
    stamp = read(live.OUT)
    verify(stamp["evaluation"])
    cases = stamp["replies"]
    records = {
        row["name"]: row["reply"] for row in load_rows(live.FOLDER / "events.jsonl.gz", stamp["ledger"])
    }
    assert len(cases) == 15 and len(records) == stamp["requests"]
    agent, card = Model.load(ASSISTANT, device="cpu", expected=NATIVE)
    extended = None
    outcomes = []
    initial = agent.model.shelf
    try:
        editor = Reader.attach(agent, card, LEARNED)
        for member in editor.shared.members.values():
            member.module = Checked(member.module)
        extended = ReadingRoom.extend(initial, ".", ROOM)
        selected = list(live.sample(agent.joint))
        assert len(selected) == len(cases)
        for i, row in enumerate(cases):
            if all(row["checks"].values()):
                continue
            old, query, decision, r, steps = selected[i]
            assert all(row[k] == v for k, v in old.items())
            browser = records["original-" + str(i)]
            packet, _ = live.inspect(agent.joint, browser)
            q = agent.see(query)
            trace1, a = invoke(agent, editor, q, initial)
            trace2, b = invoke(agent, editor, q, extended)
            assert a["packet"] == r["packet"] and a["actions"] == steps["actions"]
            assert b["packet"] == packet["packet"] and b["actions"] == [
                s["action"] for s in browser["trace"]["steps"]
            ]
            assert a["record"] == b["record"] and a["title"] == b["title"] == browser["trace"]["head"]
            assert trace1["call"] == trace2["call"] and trace1["lookup_route"] == trace2["lookup_route"]
            assert a["key"] == b["key"] and a["selected"] == b["selected"]
            assert a["raw"] == r["raw"] and b["raw"] == browser["raw"]
            before = dict(zip(a["stage"], a["images"], strict=True))
            after = dict(zip(b["stage"], b["images"], strict=True))
            assert before.items() < after.items()
            difference = sorted(after.keys() - before.keys())
            assert len(difference) == 1
            # Remove just the new image for this one entry from the extended room.
            name = a["key"]
            limited = ReadingRoom(
                extended.sources,
                extended.archives,
                {k: v for k, v in extended.extra.items() if k != name},
                "test-only",
            )
            trace3, c = invoke(agent, editor, q, limited)
            assert c == a and trace1 == trace3
            outcomes.append(
                dict(
                    **old,
                    first=a["packet"],
                    second=b["packet"],
                    reversal=c["packet"],
                    original_count=len(before),
                    current_count=len(after),
                    added=difference,
                    record_sha256=a["record"],
                    same_lookup=True,
                    same_editor=True,
                    live_action_exact=True,
                    original_action_exact=True,
                )
            )
    finally:
        if extended:
            agent.model.shelf = extended
        agent.close()
    assert len(outcomes) == 1
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            base=initial.identity,
            model=NATIVE,
            room=ROOM,
            live=pin,
            edition_replays=outcomes,
            cost=receipt(cg, t),
        ),
    )
    print("verified", sha(OUT), outcomes[0]["added"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
