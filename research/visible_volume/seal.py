"""Replay the page renders, selected window, glyph question and writer return."""

from base64 import b64decode
from collections import Counter
import sys
from transformers import AutoProcessor
from equisymbol import reading_switch as sw, visible_book as v
from equisymbol.day import desk
from research.reading_field import fetch
from . import study as s, answer
from .study import c, d


def verify(proc, response, question, picture):
    assert response["mode"] == "ask" and response["model"] == "8b"
    r = response["reading"]["reply"]
    assert r["engine"] == "general"
    ids = r["ids"]
    assert ids and len(ids) <= desk.GENERATE and not set(ids[:-1]) & {151645, 151643}
    eos = ids[-1] in (151645, 151643)
    assert (eos and r["stop"] == "eos") or (
        not eos and r["stop"] == "limit" and len(ids) == desk.GENERATE
    )
    word = desk.decode(proc.tokenizer, ids[:-1] if eos else ids)
    assert word == (r["text"] or "")
    if word:
        display = response["images"]["answer"]
        packet = sw.observe(b64decode(display["eqg"], validate=True)).marks
        assert (
            packet is not None
            and not packet.corrections
            and sw.spelling(packet) == word
        )
        assert sw.card(packet) == r["answer"] and desk.display(packet) == display
    else:
        assert not response["images"] and r["answer"] is None
    _, q, img, past = desk.request(answer.prompt(picture, question))
    messages, images, src, key, marks = desk.conversation(img, past, q, None)
    info = r["details"]
    assert key == info["question"] and marks == info["signs"] and src == info["source"]
    assert (
        info["photos"] == len(images) == 1
        and list(images[0].size) == info["image_sizes"][0]
    )
    text = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert c.digest(text) == info["rendered"]
    return len(word)


def collect(pin):
    answers = s.read("answers", pin)
    requests = list(answer.method_orders(answers["rank"]))
    rows = list(c.consume(s.RESPONSES, answers["replies"]))
    assert len(rows) == len(requests) == 112
    for (case, q, orders), row in zip(requests, rows, strict=True):
        assert (case["group"], q["row"], q["ink"]) == (
            row["group"],
            row["row"],
            row["query"],
        )
        assert {k: a[0] if a else None for k, a in orders.items()} == row["pages"]
    return answers, requests, rows


def main(pin):
    t, b = s.start("freeze", s.file("answers"), s.R / "seal.py", *answer.inputs())
    release, requests, rows = collect(pin)
    assert release["joules"] == answer.metric.money(release["before"], release["after"])
    ranks = s.read("rank", release["rank"])
    pages = list(c.consume(s.RANKS, ranks["ranks"]))
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    counts = Counter()
    current = None
    for (case, q, orders), row in zip(requests, rows, strict=True):
        g = case["group"]
        if g != current:
            raw = d.document(case).read_bytes()
            current = g
            print("checked through", g - 1, flush=True)
        requested = [p for p in row["pages"].values() if p is not None]
        images = answer.render(raw, requested)
        assert row["pixels"] == {str(k): c.digest(vv) for k, vv in images.items()}
        actual = {c.digest(z): z for z in images.values()}
        assert actual.keys() == row["replies"].keys()
        for k, item in row["replies"].items():
            counts["output_glyphs"] += verify(proc, item, q["text"], actual[k])
            counts["physical"] += 1
        counts["conditions"] += len(orders)
        counts["missing"] += len(orders) - len(requested)
        seen = set()
        for field in ("match", "bm25"):
            if not orders[field]:
                continue
            p = orders[field][0]
            if p in seen:
                continue
            seen.add(p)
            view = v.probe.read(raw, p - 1)
            assert v.measure(view)[0] == pages[g]["headers"][p - 1]
            counts["pixel_replays"] += 1
    assert (
        counts["physical"] == release["counts"]["calls"] and counts["conditions"] == 560
    )
    s.end(
        "freeze",
        t,
        b,
        rank=release["rank"],
        answers=pin,
        verified=counts,
        rows=release["replies"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
