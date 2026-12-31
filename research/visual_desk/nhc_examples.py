"""Publish the first photographed hit and miss with their original short answer streams."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from .nhc_browser import chosen
from .nhc import sha, dump, checked, ROOT, PUBLIC
from .nhc_panel import sources
from .nhc_read import RUN, check_panel
from .nhc_score import recovered


def add_words(used, item, words, limit=22):
    if words is None or not words.strip() or len(words) > 150:
        return False
    add = len(words.split())
    if used[item] + add > limit:
        return False
    used[item] += add
    return True


def inspect(pin, live, name):
    assert __debug__ and name.isalnum()
    session = json.loads(checked(ROOT / name / "result.json", live))
    assert session["initial"] == pin and session["verified"]
    assert session["source"] == sha(Path("research/visual_desk/nhc_browser.py"))
    panel = check_panel()
    refs = json.loads(checked(ROOT / "keys.json", panel["reference"]))
    cases = list(chosen(pin))
    assert cases and len(session["rows"]) == 2 * len(cases)
    assets = {}
    ledger = []
    documents = sources()
    words = Counter()
    for tag, first, page, ask, meta in cases:
        idx = first["source"]
        entry = documents[idx - 1]
        assert entry["i"] == idx and entry["page"] == 2
        (key,) = [v for v in refs if v["id"] == first["id"]]
        (q,) = [v for v in panel["questions"] if v["id"] == key["id"]]
        assert (
            q["report"] == idx and sha(page) == q["page"] and sha(ask) == first["query"]
        )
        address = first["id"]
        readers = []
        for phone, form in [(False, "desktop"), (True, "phone")]:
            (r,) = [
                x for x in session["rows"] if x["phone"] is phone and x["tag"] == tag
            ]
            assert r["matched"] and r["id"] == address and r["page"] == sha(page)
            assert r["question"] == sha(ask) and r["pdf"] == (
                None if phone else entry["sha"]
            )
            assert r["display"] == sha(ROOT / name / form / (tag + ".png"))
            assert r.get("answer") == first.get("answer")
            readers.append(r)
        item = dict(
            tag=tag,
            id=address,
            document=entry["url"],
            source=entry["sha"],
            page=2,
            image=sha(page),
            question=q["question"],
            query=sha(ask),
            results=readers,
            exact=first["exact"],
            located=first["located"],
            hit=first["hit"],
        )
        assert (tag == "success") == item["hit"]
        assets[tag + "-question.png"] = ask
        if meta:
            folder = RUN / first["folder"]
            packet = checked(folder / "answer.eqg", first["answer"])
            painted = checked(folder / "answer.png", first["image"])
            cell, _ = recovered(meta, folder, "answer")
            assert first["text"] == meta["strips"]["answer"]["text"]
            item.update(
                action=first["action"],
                glyphs=len(cell.ink),
                packet=sha(packet),
                png=sha(painted),
                precision=first["precision"],
                recall=first["recall"],
            )
            if add_words(words, idx, first["text"]):
                item.update(returned=first["text"])
                assets[tag + "-answer.eqg"] = packet
                assets[tag + "-answer.png"] = painted
        else:
            item.update(action="input_failure")
        if add_words(words, idx, key["text"]):
            item["expected"] = key["text"]
        ledger.append(item)
    return dict(
        program=sha(Path(__file__)),
        initial=pin,
        browser=live,
        rows=ledger,
        assets={k: sha(v) for k, v in assets.items()},
        verified=True,
    ), assets


def main(pin, live, name="screen1"):
    result, assets = inspect(pin, live, name)
    dest = PUBLIC / "report-cases"
    dest.mkdir(exist_ok=False)
    for f, raw in assets.items():
        path = dest / f
        path.write_bytes(raw)
        assert result["assets"][f] == sha(path)
    print(len(assets), dump(dest / "examples.json", result))


if __name__ == "__main__":
    main(*sys.argv[1:])
