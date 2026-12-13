"""Standalone regression case on the interactive catalogue, after the scientific decision."""

import sys
import time
from radial.stream_illustrated_writer import HERE
from radial.stream_reading_room import ReadingRoom
from research.emit_stream_question_transfer import (
    ARMS,
    FREEZE,
    BASELINE,
    PRIOR,
    MATCH,
    first,
    varied,
    boundary,
    transferred,
    settings,
)
from research.stream_question_transfer import REGRESSION, PUB, HOME
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows


def run(pin, check, room):
    t = time.perf_counter()
    cg = cpu()
    out = PUB / "regression.json"
    assert not out.exists() and sha(PUB / "result.json") == pin
    assert sha(PUB / "recount.json") == check and read(PUB / "recount.json")["result"] == pin
    assert sha(FREEZE) == read(PUB / "result.json")["freeze"]
    s = read(FREEZE)["settings"]
    assert s == settings(s["panel"], s["fit"])
    a, card = first.Model.load(first.DEPLOY, device="cpu", expected=s["writer"]["parent"]["card"])
    stats = {}
    try:
        author = first.Illustrator.attach(a, card, first.AUTH)
        agents = {
            "spell": author,
            "varied": first.Reader(author, varied.restore(BASELINE, device="cpu")),
            "boundary": first.Reader(author, boundary.restore(PRIOR, device="cpu")),
        }
        for key in MATCH:
            agents[key] = first.Reader(author, transferred.restore(s["fit"], arm=key))
        a.model.shelf = ReadingRoom.extend(a.model.shelf, HERE, room)
        q = a.see(REGRESSION)
        key = {}
        archived = []
        for arm in ARMS:
            visit = agents[arm].consult(q)
            page = visit.page
            k = page.head if page is not None else None
            if k not in key:
                reply = author.write(q, visit)
                key[k] = len(archived)
                archived.append(first.store(a, reply))
            i = key[k]
            body = archived[i]["trace"]
            trace = body["answer"]["reply"]
            photos = list(dict.fromkeys(x["image"] for x in body["illustrations"]))
            labels = {x["image"]: x["stage"] for x in body["illustrations"]}
            stats[arm] = dict(
                title=visit.literal,
                found=k,
                response=i,
                stop=trace["stop"],
                reading="shuǐ" in (body["answer"]["raw"] or ""),
                pictures=[labels[photos[a]] for a in trace["addresses"]],
            )
            print(arm, stats[arm], flush=True)
    finally:
        a.close()
    mark = save_rows(HOME / "regression.jsonl.gz", archived)
    write(
        out,
        dict(
            result=pin,
            check=check,
            interactive=room,
            records=mark,
            prompt=REGRESSION,
            separate=True,
            methods=stats,
            code=sha(__file__),
            cost=receipt(cg, t),
        ),
    )
    print("ok", sha(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
