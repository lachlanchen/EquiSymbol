"""Standard-library client for the local visual article reader."""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from ilm_client import Reader, ReadingError, _item, _load


@dataclass(frozen=True)
class Answer:
    record: dict
    files: dict[str, bytes]
    processing: dict
    reused: bool

    @property
    def text(self):
        r = self.record.get("reply")
        return r["proposed"]["text"] if r else None

    @property
    def hits(self):
        return self.record["hits"]

    def save(self, path):
        root = Path(path)
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in self.files.items():
            with (root / name).open("xb") as f:
                f.write(data)
        with (root / "reading.json").open("x", encoding="utf-8") as f:
            json.dump(self.record, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")


def _packet(response):
    rec = response["record"]
    if rec["format"] != "EquiSymbol/Article/1" or rec["method"] != "match":
        raise ReadingError("Unsupported article response")
    hashes = rec["hashes"]
    if set(hashes) != set(response["files"]) or not hashes:
        raise ReadingError("Incomplete article response")
    files = {}
    for name, code in response["files"].items():
        if not re.fullmatch(r"[a-zA-Z0-9][A-Za-z0-9_-]{0,95}\.(?:png|eqg)", name):
            raise ReadingError("Unexpected file name")
        data = b64decode(code, validate=True)
        signature = b"eqglyph\x01" if name.endswith(".eqg") else b"\x89PNG\r\n\x1a\n"
        if not data.startswith(signature) or sha256(data).hexdigest() != hashes[name]:
            raise ReadingError("Damaged reply")
        files[name] = data

    def trace(v, id):
        if hashes[id + ".eqg"] != v["eqg"] or hashes.get(id + ".png") != v.get("png"):
            raise ReadingError("Evidence address mismatch")

    trace(rec["question"], "question")
    hits = rec["hits"]
    if not 1 <= len(hits) <= 5 or len(hits) != min(rec["candidates"], 5):
        raise ReadingError("Unexpected number of results")
    for i, hit in enumerate(hits, 1):
        if hit["rank"] != i:
            raise ReadingError("Altered rank")
        trace(hit["reading"], f"result-{i}")
    reply = rec.get("reply")
    if reply:
        trace(reply["original"], "original")
        trace(reply["proposed"], "answer")
        rank = reply["rank"]
        if not 1 <= rank <= len(hits):
            raise ReadingError("Missing evidence")
        if reply["source"] == "quote":
            a, b = reply["start"], reply["end"]
            item = hits[rank - 1]["reading"]
            if not (
                0 <= a < b <= item["marks"]
                and b - a == reply["proposed"]["marks"]
                and b - a == reply["original"]["marks"]
            ):
                raise ReadingError("Invalid quote")
            if item["photo"] and item["boxes"][a:b] != reply["boxes"]:
                raise ReadingError("Lost quote location")
        elif (
            reply["source"] != "learned"
            or reply.get("boxes")
            or reply["start"] is not None
            or reply["end"] is not None
        ):
            raise ReadingError("Unexpected answer origin")
    if not re.fullmatch(r"[0-9a-f]{64}", response["continuation"]):
        raise ReadingError("Bad continuation")
    return Answer(rec, files, response["processing"], response["reused"])


class Article:
    """Use one local index and an independent question on each call."""

    def __init__(self, port=8269, *, timeout=420):
        self.client = Reader(port=port, timeout=timeout)
        self.ticket = None

    def ask(
        self,
        question,
        source=None,
        *,
        first=None,
        last=None,
        rank=1,
        answer=True,
        compose=False,
    ):
        data = dict(
            room="papers",
            question=_item(question),
            rank=rank,
            compose=compose,
            answer=answer,
        )
        pdf = None
        if source is None:
            if not self.ticket or first is not None or last is not None:
                raise ValueError("Choose a document before querying it")
            data["continuation"] = self.ticket
        else:
            self.ticket = None
            raw = _load(source, 256 << 20)
            if isinstance(raw, bytes) and raw.startswith(b"%PDF-"):
                pdf = raw
            else:
                data["page"] = _item(raw)
            if first is not None:
                data["first"] = first
            if last is not None:
                data["last"] = last
        response = self.client._exchange("/book" if pdf else "/read", data, pdf)
        try:
            result = _packet(response)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise ReadingError("Unverifiable article") from exc
        self.ticket = response["continuation"]
        return result

    def forget(self):
        self.ticket = None
        self.client._exchange("/forget", {})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.ticket:
            self.forget()
