"""Reconstruct the full visual and conversational record before joining any answer."""

from collections import Counter
import sys
from zipfile import ZipFile
from transformers import AutoProcessor
from equisymbol import reading_switch as sw, rolling_report as app
from research.reading_field import fetch
from . import data, study as s, emit
from .study import c


def packets(z, seen, card):
    if card is None:
        return None
    key = card["sha"]
    payload = z.read(key)
    assert c.digest(payload) == key
    packet = sw.observe(payload).marks
    assert packet is not None and not packet.corrections and sw.card(packet) == card
    seen.add(key)
    return packet


def verify(proc, view, history, q, reply):
    assert reply.engine == "general" and reply.original is None
    ids = list(reply.ids)
    eos = ids[-1] in (151645, 151643)
    assert (
        (eos or len(ids) == 96)
        and len(ids) <= 96
        and not any(i in (151645, 151643) for i in ids[:-1])
    )
    text = proc.tokenizer.decode(
        ids[:-1] if eos else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    assert text == (reply.text or "") and reply.stop == ("eos" if eos else "limit")
    messages = app.packed(view, history, q)
    prompt = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image = app.packed_image(view)
    assert reply.details["prompt"] == c.digest(prompt) and reply.details["images"] == 1
    assert reply.details["size"] == list(image.size) and reply.details[
        "pixels"
    ] == c.digest(image.tobytes())
    assert reply.details["input_pieces"] <= 12288


def collection(pin):
    raw = s.read("answers", pin)
    trained = s.read("train", raw["fit"])
    source = data.sources(trained["panel"])
    assert trained["panel"] == raw["panel"] and raw["n"] == 3 * len(source)
    cases = list(c.consume(s.ledger("replies"), raw["answers"]))
    c.check(emit.ARCHIVE, raw["streams"])
    assert len(cases) == raw["n"]
    return raw, trained, source, cases


def main(pin):
    t, b = s.begin(
        "freeze",
        s.file("panel"),
        s.file("train"),
        s.file("answers"),
        s.ROOT / "emit.py",
        s.ROOT / "seal.py",
        s.ROOT / "data.py",
        s.READER,
        s.CAMERA,
    )
    raw, trained, source, rows = collection(pin)
    assert emit.metric.money(raw["before"], raw["after"]) == raw["joules"]
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    eyes = {k: emit.get_reader(trained, k) for k in s.STOCK}
    counts = Counter()
    timing = Counter()
    seen = set()
    with ZipFile(s.PAGES) as pictures, ZipFile(emit.ARCHIVE) as z:
        for i, r in enumerate(source):
            image = pictures.read(r["source"])
            assert c.digest(image) == r["source"]
            view = sw.observe(image)
            assert view.marks is None
            for j, mode in enumerate(emit.STAGES[i % len(emit.STAGES)]):
                actual = rows[i * 3 + j]
                assert (actual["arm"], actual["index"], actual["source"]) == (
                    mode,
                    i,
                    r["source"],
                )
                assert (
                    emit.metric.money(actual["before"], actual["after"])
                    == actual["joules"]
                )
                history = []
                for q, row in zip(r["questions"], actual["turns"], strict=True):
                    assert row["ns"] > 0
                    timing[mode] += row["ns"]
                    question = packets(z, seen, row["question"])
                    assert (
                        sw.spelling(question) == q
                        and question.payload == sw.printed(q).payload
                    )
                    plan = None
                    if mode in eyes:
                        plan = eyes[mode].read(
                            [a.ink for a, _ in history] + [question.ink],
                            [
                                v.text if v.stop in ("eos", "complete") else None
                                for _, v in history
                            ],
                        )
                    assert plan == row["plan"]
                    u = row["reply"]
                    answer = packets(z, seen, u["answer"])
                    reply = sw.Reply(
                        u["engine"],
                        u["stop"],
                        answer,
                        ids=tuple(u["ids"]),
                        details=u["details"],
                    )
                    assert reply.record() == u
                    if u["text"]:
                        assert sw.printed(u["text"]).payload == answer.payload
                    if plan is not None and plan["program"] is not None:
                        assert (
                            reply.engine == "calculation"
                            and reply.stop == "complete"
                            and not reply.ids
                        )
                        assert plan["program"]["result"] == reply.text
                    else:
                        verify(proc, view, history, question, reply)
                    history.append((question, reply))
                    counts[mode + "/" + reply.engine] += 1
                    counts["turns"] += 1
    with ZipFile(emit.ARCHIVE) as z:
        assert (
            seen == set(z.namelist()) and len(seen) == len(z.namelist()) == raw["keys"]
        )
    assert timing == raw["request_ns"] and counts["turns"] == 3 * sum(
        len(a["questions"]) for a in source
    )
    print(dict(counts), flush=True)
    s.end(
        "freeze",
        t,
        b,
        counts=counts,
        n=raw["n"],
        raw=pin,
        fit=raw["fit"],
        panel=raw["panel"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
