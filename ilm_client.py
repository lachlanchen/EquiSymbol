#!/usr/bin/env python3
"""Standard-library client for a local EquiSymbol reader.

Pass str for language, Path for a document, bytes for pictures or EQG/EQP,
or a list of native token IDs. No model or browser is loaded by this file.
"""

from __future__ import annotations

import argparse
from base64 import b64encode, b64decode
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
from math import isfinite
from pathlib import Path
import re
from typing import Mapping
from types import MappingProxyType


class ReadingError(RuntimeError):
    """No complete, verifiable transport response was received."""


def _load(value, limit):
    if isinstance(value, Path):
        text_file = value.suffix.casefold() == ".txt"
        if text_file:
            limit = min(limit, 4 * 8192 + 3)
        if not value.is_file() or not 0 < value.stat().st_size <= limit:
            raise ValueError("Use a nonempty file within the page limit")
        with value.open("rb") as stream:
            value = stream.read(limit + 1)
        if text_file:
            if len(value) > limit:
                raise ValueError("Shorten the UTF-8 file")
            value = value.decode("utf-8-sig")
    if isinstance(value, bytes) and not 0 < len(value) <= limit:
        raise ValueError("Input exceeds the page limit or is empty")
    return value


def _item(value):
    value = _load(value, 32 << 20)
    if isinstance(value, str):
        if not value.strip() or len(value) > 8192 or "\x00" in value:
            raise ValueError("Supply a short nonempty input")
        return dict(kind="text", value=value)
    if isinstance(value, (list, tuple)):
        if not 1 <= len(value) <= 8192 or any(
            not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < 2**31
            for i in value
        ):
            raise ValueError("Use nonnegative native token IDs")
        return dict(kind="ids", value=list(value))
    if not isinstance(value, bytes):
        raise TypeError("Expected str, Path, image bytes, marks or native IDs")
    if value.startswith(b"%PDF-"):
        raise ValueError("Use the document argument for a PDF")
    kind = (
        "eqg"
        if value.startswith(b"eqglyph\x01")
        else "eqp"
        if value.startswith(b"EQPpos01")
        else "photo"
    )
    return dict(kind=kind, value=b64encode(value).decode("ascii"))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ReadingError("Duplicate key in response")
    return obj


def _integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _whole_page(r, decoded):
    """Check the model's selected window against the returned physical interval."""
    a = r["attention"]
    n = r["marks"]
    q = len(r["fields"]["question"])
    if not 1 <= q <= 256 or not 1 <= n <= 4096 or r["model"]["system"] != "joint":
        raise ReadingError("Invalid whole-page source")
    w = min(n, 960 - q)
    step = 960 - q - 191
    hops = (n - w + step - 1) // step
    origins = [(j * (n - w)) // max(1, hops) for j in range(hops + 1)]
    edges = (
        [0] + [(left + w - 95 + t) // 2 for left, t in zip(origins, origins[1:])] + [n]
    )
    k = a["index"]
    i, j = r["location"]["answer"]
    p = r["projection"]
    if not (
        all(
            _integer(x)
            for x in (a["group"], k, a["windows"], *a["context"], *a["starts"])
        )
        and a["group"] in (0, 1)
        and 0 <= k <= hops
        and a["windows"] == hops + 1
        and a["context"] == [origins[k], origins[k] + w]
        and a["starts"] == edges[k : k + 2]
        and edges[k] <= i < edges[k + 1]
        and j <= origins[k] + w
        and all(
            type(x) in (float, int) and isfinite(x) for x in (a["score"], a["cutoff"])
        )
        and a["above"] is (a["score"] >= a["cutoff"])
        and decoded.get("reading.eqg")
        and decoded.get("reading.png")
        and len(p) == j - i
        and all(
            len(b) == 4
            and all(_integer(v) for v in b)
            and 0 <= b[0] < b[2]
            and 0 <= b[1] < b[3]
            for b in p
        )
    ):
        raise ReadingError("Invalid whole-page answer address or visual projection")


def _notice(record, decoded):
    mode = record["mode"]
    answer, stop, complete = record["copy"], record["stop"], record["complete"]
    choice = record["decision"]
    forms = record["forms"]
    if not (
        record["format"] == "EquiSymbol/Notice/1"
        and record["task"] == mode
        and set(forms) == {"source", "question"}
        and all(k in ("text", "tokens", "image", "glyphs") for k in forms.values())
    ):
        raise ReadingError("Invalid quotation source")
    if mode in ("quote", "passage"):
        if choice is not None or complete is not True:
            raise ReadingError("Expected an unconditional quotation")
    elif not (
        isinstance(choice, dict)
        and set(choice) == {"group", "accepted", "score", "cutoff"}
        and _integer(choice["group"])
        and choice["group"] in (0, 1)
        and all(
            type(choice[k]) in (int, float) and isfinite(choice[k])
            for k in ("score", "cutoff")
        )
        and choice["accepted"] is complete is (choice["score"] >= choice["cutoff"])
    ):
        raise ReadingError("Invalid support decision")
    n = record["length"]
    if not complete:
        if (
            decoded
            or answer is not None
            or stop != "withheld"
            or n != 0
            or not _integer(n)
            or set(record)
            - {
                "format",
                "mode",
                "task",
                "model",
                "forms",
                "decision",
                "length",
                "complete",
                "stop",
                "copy",
                "sha256",
                "seconds",
            }
        ):
            raise ReadingError("A withheld answer cannot contain quotation data")
    else:
        span = record["location"]
        lo, hi = span["answer"]
        marks = record["marks"]
        src, q = record["fields"]["source"], record["fields"]["question"]
        if not (
            all(_integer(i) for i in (n, marks, lo, hi))
            and 0 <= lo < hi <= marks == len(src)
            and len(q) > 0
            and (mode == "passage" or marks + len(q) <= 960)
            and 1 <= hi - lo == n == len(record["positions"]) <= 96
            and stop == "interval"
            and span["quotation"] == [max(lo - 32, 0), min(marks, hi + 32)]
            and record["boxes"] == src[lo:hi]
            and all(
                len(b) == 4
                and all(_integer(i) for i in b)
                and 0 <= b[0] < b[2]
                and 0 <= b[1] < b[3]
                for b in src + q + record["positions"]
            )
            and all(
                decoded.get(k)
                for k in (
                    "answer.eqg",
                    "answer.png",
                    "question.eqg",
                    "question.png",
                    "source.eqg",
                    "source.png",
                    "excerpt.png",
                    "source-marked.png",
                )
            )
        ):
            raise ReadingError("Missing or invalid source marks")
        if mode == "passage":
            _whole_page(record, decoded)
    return answer, stop, complete


def _money(record, files):
    """Verify all 24 pen paths, mode choices and the exact stream partition."""
    if record["format"] != "EquiSymbol/Amounts/1" or record["reader"] not in (
        "outside",
        "set",
    ):
        raise ReadingError("Different receipt reader")
    width, height = record["source"]["size"]
    names = ("subtotal", "tax", "total", "cash", "change")
    alphabet = "0123456789.,+-"
    if record["reader"] == "set":
        names = ("total",)
        alphabet += "RM$ "
    if (
        not all(_integer(i) and i >= 1 for i in (width, height))
        or width * height > 36000000
    ):
        raise ReadingError("Wrong image size")
    if len(record["site_boxes"]) != 24 or len(record["paths"]) != 24:
        raise ReadingError("Lost a receipt location")
    transcribed = [None]
    for path, box in zip(record["paths"], record["site_boxes"]):
        x, y, a, b = box
        if (
            not all(_integer(i) for i in box)
            or not 0 <= x <= a <= width
            or not 0 <= y <= b <= height
        ):
            raise ReadingError("Location outside the receipt")
        if len(path) != 40 or not all(
            _integer(i) and 0 <= i <= len(alphabet) for i in path
        ):
            raise ReadingError("Unexpected event in a reading")
        marks = "".join(
            alphabet[j - 1] for j, last in zip(path, [0] + path[:-1]) if j and j != last
        )
        transcribed.append(marks or None)
    need = {"source.png"}
    cursor = 0
    available = False
    partial = False
    vals = {}
    for label, f, scores in zip(names, record["fields"], record["scores"], strict=True):
        if len(scores) != 25 or not all(
            type(x) in (int, float) and isfinite(x) for x in scores
        ):
            raise ReadingError("Invalid location scores")
        j = max(range(25), key=scores.__getitem__)
        box = record["site_boxes"][j - 1] if j else None
        v = transcribed[j] if j else "?"
        observed = bool(j and box[0] < box[2] and box[1] < box[3])
        status = "absent" if not j else ("complete" if v and observed else "incomplete")
        end = cursor + len(v or "")
        if not (
            f["name"] == label
            and _integer(f["site"])
            and f["site"] == j
            and f["status"] == status
            and f["value"] == v
            and f["box"] == box
            and f["range"] == [cursor, end]
            and f["witness"] == (label + "-source.eqg" if observed else None)
            and f["answer"] == (label + ".eqg" if v else None)
        ):
            raise ReadingError("The selected field differs from its marks")
        for name in (f["witness"], f["answer"]):
            if name:
                need.update((name, name[:-4] + ".png"))
        vals[label] = v if status == "complete" else None
        available |= status == "complete"
        partial |= status == "incomplete"
        cursor = end
    if cursor:
        need.update(("answer.eqg", "answer.png"))
    stop = "partial" if partial else ("assigned" if available else "none")
    if (
        vals != record["values"]
        or set(files) != need
        or cursor != record["length"]
        or record["stop"] != stop
        or record["complete"] is not (stop == "assigned")
        or any(
            not v.startswith(
                b"eqglyph\x01" if k.endswith(".eqg") else b"\x89PNG\r\n\x1a\n"
            )
            for k, v in files.items()
        )
    ):
        raise ReadingError("Incomplete receipt evidence")
    return None, stop, stop == "assigned"


def _study(record, files):
    """Verify a complete turn, including the physical provenance of a quotation."""
    row = record["reading"]
    page = record["page"]
    role = row["action"]
    mapping = row.get("view")
    changed = row.get("changed")
    if not (
        isinstance(changed, list)
        and all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i < page["marks"]
            for i in changed
        )
        and sorted(set(changed)) == changed
        and bool(mapping) == bool(changed)
    ):
        raise ReadingError("Invalid change list for the page")
    if changed:
        if not (
            page["marks"] == mapping["marks"] == len(mapping["boxes"])
            and files.get("view.eqg")
            and files.get("view.png")
            and sha256(files["view.eqg"]).hexdigest()
            == mapping["packet"]
            != page["packet"]
            and sha256(files["view.png"]).hexdigest() == mapping["png"]
        ):
            raise ReadingError("Different layer or count of visible marks")
    elif "view.eqg" in files or "view.png" in files:
        raise ReadingError("Unexpected proposed view")
    location = row.get("evidence")
    n = record["number"]
    if not (
        record["format"] == "EquiSymbol/Study/1"
        and row["number"] == row["turn"] == n
        and n in range(1, 129)
        and record["ready"] is (n < 128)
        and record["follow"] is (n > 1)
        and role in ("declined", "quote", "learned")
        and record["stop"] == role
        and record["complete"] is (role != "declined")
        and page["packet"] == row["page"]
        and record["question"] == row["question"]
        and 1 <= row["page_marks"] == page["marks"] <= 4096
    ):
        raise ReadingError("Incomplete document conversation")
    for name, obj, limit in (
        ("page", page, 4096),
        ("question", row["question"], 256),
        ("source", row["source"], 96),
        ("answer", row["answer"], 96),
    ):
        raw = files.get(name + ".eqg")
        pic = files.get(name + ".png")
        if not (
            raw
            and pic
            and sha256(raw).hexdigest() == obj["packet"]
            and sha256(pic).hexdigest() == obj["png"]
            and 1 <= obj["marks"] == len(obj["boxes"]) <= limit
        ):
            raise ReadingError("Missing visual evidence")
    if role == "quote":
        if not location:
            raise ReadingError("No citation for quotation")
        a, b = location["start"], location["stop"]
        if not (
            0 <= a < b <= page["marks"]
            and b - a == row["source"]["marks"]
            and location["boxes"] == page["boxes"][a:b]
            and files.get("page-marked.png")
            and files.get("context.png")
            and sha256(files["context.png"]).hexdigest() == location["preview"]
        ):
            raise ReadingError("The quotation does not point to this page")
    elif location is not None or row["source"]["packet"] != row["answer"]["packet"]:
        raise ReadingError("A learned answer cannot claim a page citation")
    entry = row.get("support")
    capture = row.get("capture")
    if (
        row.get("network") in ("printed", "motion")
        and row.get("question_format") == "image"
    ):
        if not (
            capture
            and 1
            <= capture["marks"]
            == len(capture["boxes"])
            == row["question"]["marks"]
            <= 256
            and all(
                files.get("query-capture." + ext)
                and sha256(files["query-capture." + ext]).hexdigest() == capture[key]
                for ext, key in [("png", "png"), ("eqg", "packet")]
            )
        ):
            raise ReadingError("The original question was lost")
    elif capture or {"query-capture.png", "query-capture.eqg"}.intersection(files):
        raise ReadingError("Unexpected question capture")
    if row.get("network") in ("cited", "printed"):
        if not entry:
            raise ReadingError("The reader has no proposed supporting region")
        start, end = entry["start"], entry["stop"]
        strip = entry["stream"]
        if not (
            0 <= start < end <= page["marks"]
            and end - start == strip["marks"] <= 256
            and page["boxes"][start:end] == entry["boxes"]
            and files.get("page-support.png")
            and sha256(files["page-support.png"]).hexdigest() == entry["preview"]
            and files.get("support.eqg")
            and sha256(files["support.eqg"]).hexdigest() == strip["packet"]
            and files.get("support.png")
            and sha256(files["support.png"]).hexdigest() == strip["png"]
        ):
            raise ReadingError("Proposed source region does not match its visual files")
    elif entry is not None:
        raise ReadingError("Unexpected support field")
    return row["answer"]["text"], role, record["complete"]


def _checked(response):
    record = response["record"]
    files = response["files"]
    if (
        not isinstance(record, dict)
        or not isinstance(files, dict)
        or not isinstance(record.get("sha256"), dict)
    ):
        raise ReadingError("Missing response manifest")
    hashes = record["sha256"]
    if set(files) != set(hashes):
        raise ReadingError("File set does not match its manifest")
    decoded = {}
    for k, s in files.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,160}", k)
            or k == "record.json"
        ):
            raise ReadingError("Unexpected file name")
        b = b64decode(s, validate=True)
        if sha256(b).hexdigest() != hashes[k]:
            raise ReadingError("File and digest differ")
        decoded[k] = b
    mode = record["mode"]
    answer = None
    stem = "answer"
    if mode in ("discuss", "short"):
        a = record["answer"]
        stem = "written"
        answer, stop, complete = a["text"], a["stop"], a["valid"]
    elif mode == "study":
        answer, stop, complete = _study(record, decoded)
    elif mode == "receipt":
        answer, stop, complete = _money(record, decoded)
    elif mode in ("quote", "screen", "passage"):
        answer, stop, complete = _notice(record, decoded)
    elif mode == "highlight":
        answer, stop, complete = record["copy"], record["stop"], record["complete"]
        n = record["length"]
        span = record["location"]
        lo, hi = span["answer"]
        a, b = span["quotation"]
        rows = record["fields"]
        src, q = rows["source"], rows["question"]
        marks = record["marks"]
        if not (
            record["format"] == "EquiSymbol/Highlight/1"
            and record["task"] == mode
            and complete is True
            and stop == "interval"
            and all(
                _integer(i)
                for i in [
                    lo,
                    hi,
                    a,
                    b,
                    n,
                    marks,
                    src["visible"],
                    q["visible"],
                    span["windows"],
                ]
            )
            and 0 <= lo < hi <= marks <= 8192
            and (a, b) == (max(0, lo - 32), min(marks, hi + 32))
            and 1 <= n == hi - lo <= 128
            and marks == src["visible"] == len(src["boxes"])
            and 1 <= q["visible"] == len(q["boxes"]) <= 128
            and q["form"] in ("image", "glyphs", "text", "tokens")
            and record["boxes"] == src["boxes"][lo:hi]
            and len(record["positions"]) == n
            and span["windows"] >= 1
            and type(span["score"]) in (float, int)
            and isfinite(span["score"])
            and (
                (answer is None and src["form"] in ("image", "glyphs"))
                or (
                    isinstance(answer, str)
                    and src["form"] in ("text", "tokens")
                    and len(answer) == n
                )
            )
            and all(
                decoded.get(k)
                for k in (
                    "source.png",
                    "source.eqg",
                    "question.png",
                    "question.eqg",
                    "source-marked.png",
                    "excerpt.png",
                    "answer.png",
                    "answer.eqg",
                )
            )
        ):
            raise ReadingError("Invalid answer or source interval")
    elif mode == "navigate":
        answer, stop, complete = record["copy"], record["stop"], record["complete"]
        n = record["length"]
        path = record["location"]
        lo, hi = path["answer"]
        a, b = path["quotation"]
        front, last = path["evidence"]
        fields = record["fields"]["source"]
        if not (
            record["format"] == "EquiSymbol/Quotation/1"
            and record["task"] == "navigate"
            and complete
            and stop == "interval"
            and all(
                isinstance(i, int) and not isinstance(i, bool)
                for i in [lo, hi, a, b, n, front, last, record["marks"]]
            )
            and 0 <= a <= lo < hi <= b <= record["marks"] <= 8192
            and b - a <= 224
            and 0 < n == hi - lo <= 48
            and 0 <= front < last <= record["marks"]
            and last - front <= 224
            and record["marks"] == len(fields["boxes"])
            and record["boxes"] == fields["boxes"][lo:hi]
            and len(record["positions"]) == n
            and isfinite(path["log_joint"])
            and (
                (answer is None and fields["form"] in ("registered", "image", "glyphs"))
                or (
                    isinstance(answer, str)
                    and fields["form"] in ("text", "tokens")
                    and len(answer) == n
                )
            )
            and all(
                decoded.get(k)
                for k in (
                    "source.png",
                    "source.eqg",
                    "question.png",
                    "question.eqg",
                    "source-marked.png",
                    "excerpt.png",
                    "evidence.png",
                )
            )
        ):
            raise ReadingError("Invalid quotation or evidence addresses")
    elif mode == "compose":
        stop = record["stop"]
        complete = record["complete"]
        n = record["length"]
        if (
            not isinstance(n, int)
            or not 0 <= n <= 96
            or stop not in ("eos", "cap")
            or (stop == "cap" and n != 96)
            or complete != bool(n and stop == "eos")
            or len(record["trace"]) != n + 1
            or record["trace"][-1]["kind"] != stop
            or any(
                not decoded.get(k + suffix)
                for k in ("answer", "source", "question")
                for suffix in (".png", ".eqg")
            )
        ):
            raise ReadingError("Incomplete glyph record")
    elif mode == "extract":
        a = record["evidence"]
        answer, stop, complete = a["readback"], a["stop"], a["complete"]
    elif mode in record.get("written", {}):
        a = record["written"][mode]["answer"]
        stem = mode + "-written"
        answer, stop, complete = a["text"], a["stop"], a["valid"]
    elif mode == "plates":
        stop = record["selection"]["status"]
        complete = stop == "ready"
        stem = "history"
    elif mode in ("entry", "date", "form"):
        stop = record["stop"]
        complete = record["status"] in ("ready", "candidate")
    elif "reply" in record:
        a = record["reply"]
        answer, stop = a["text"], a["stop"]
        complete = a["present"] and stop != "cap"
    else:
        raise ReadingError("Unknown kind of answer")
    if mode == "inquiry":
        if not decoded.get("original.png") or not record.get("citation"):
            raise ReadingError("Missing historical page")
        art = record["illustrations"]
        if art is not None:
            if (
                art["source"]["raster"] != record["citation"]["rgb"]
                or not decoded.get("history.eqg")
                or not decoded.get("history.png")
                or any(record["sha256"].get(k) != h for k, h in art["sha256"].items())
            ):
                raise ReadingError("Wrong historical drawings")
    seconds = float(response["seconds"])
    if not isfinite(seconds) or seconds < 0:
        raise ReadingError("Wrong clock")
    if (
        not isinstance(complete, bool)
        or not isinstance(stop, str)
        or (answer is not None and not isinstance(answer, str))
    ):
        raise ReadingError("Incomplete response information")
    if complete and not all(decoded.get(stem + suffix) for suffix in (".eqg", ".png")):
        raise ReadingError("Completed answer has no visible stream")
    return Reply(
        record, MappingProxyType(decoded), answer, stop, complete, stem, seconds
    )


@dataclass(frozen=True)
class Reply:
    """A completion is a model stop. Check the page to evaluate correctness."""

    record: dict
    files: Mapping[str, bytes]
    text: str | None
    stop: str
    complete: bool
    stem: str
    seconds: float

    @property
    def glyphs(self):
        return self.files.get(self.stem + ".eqg")

    @property
    def picture(self):
        return self.files.get(self.stem + ".png")

    def summary(self):
        doc = self.record.get("citation") or {}
        return dict(
            mode=self.record["mode"],
            **(
                dict(
                    status=self.record.get("status"),
                    match=self.record.get("reading"),
                    code=((self.record.get("output") or {}).get("tag") or {}).get(
                        "text"
                    ),
                    suggestion=self.record.get("suggestion"),
                    search=self.record.get("search"),
                    condition=self.record.get("condition"),
                )
                if self.record["mode"] in ("entry", "date")
                else {}
            ),
            **(
                {
                    "range": self.record["location"]["answer"],
                    "windows": self.record["location"]["windows"],
                }
                if self.record["mode"] in ("navigate", "highlight")
                else {}
            ),
            **(
                {
                    "range": self.record.get("location", {}).get("answer"),
                    "support": self.record["decision"],
                    **(
                        {"attention": self.record["attention"]}
                        if self.record["mode"] == "passage"
                        else {}
                    ),
                }
                if self.record["mode"] in ("quote", "screen", "passage")
                else {}
            ),
            **(
                dict(
                    previous=self.record["reading"]["previous"],
                    location=self.record["reading"]["evidence"],
                    network=self.record["reading"]["network"],
                )
                if self.record["mode"] == "study"
                else {}
            ),
            **(
                {"amounts": self.record["values"]}
                if self.record["mode"] == "receipt"
                else {}
            ),
            text=self.text,
            stop=self.stop,
            complete=self.complete,
            book=doc.get("book"),
            page=doc.get("number"),
            **({"pages": doc["numbers"]} if "numbers" in doc else {}),
            seconds=self.seconds,
            glyphs=self.stem + ".eqg" if self.glyphs else None,
            picture=self.stem + ".png" if self.picture else None,
        )

    def save(self, folder):
        """Create a private new folder. Write the record last, never the session key."""
        folder = Path(folder)
        folder.mkdir(mode=0o700, exist_ok=False)
        for k, b in self.files.items():
            with (folder / k).open("xb") as f:
                f.write(b)
        with (folder / "record.json").open("x", encoding="utf8") as f:
            json.dump(self.record, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        return folder


def _reference(value):
    if isinstance(value, Reply):
        record = value.record
        data = value.files.get("original.png")
    else:
        # Fixed file names only. Never follow a path from the JSON.
        if any(
            p.is_symlink()
            for p in [value, value / "record.json", value / "original.png"]
        ):
            raise ValueError("Use the original saved reading")
        record = json.loads(
            _load(value / "record.json", 16 << 20), object_pairs_hook=_unique
        )
        data = _load(value / "original.png", 32 << 20)
    try:
        if record["mode"] not in ("plates", "inquiry", "entry", "date") or not data:
            raise ValueError("This reply has no dictionary sheet")
        if sha256(data).hexdigest() != record["sha256"]["original.png"]:
            raise ValueError("The saved page has changed")
        p = record["citation"]
        return dict(
            id=p.get("id") or record["edition"],
            number=p["number"],
            pdf=p.get("pdf") or p["original"],
            raster=p["rgb"],
        )
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("This reply has no valid citation") from exc


class Reader:
    """For one person and one active conversation on the same workstation.

    Each new ask replaces the previous conversation on this server. A follow
    request uses only the ticket from the immediately preceding reply.
    """

    def __init__(self, port=8269, timeout=300):
        if not isinstance(port, int) or not 1024 <= port <= 65535:
            raise ValueError("Use a local unprivileged port")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Specify a finite positive timeout")
        self.port = port
        self.timeout = timeout
        self._ticket = None

    def _exchange(self, path, payload=None, pdf=None):
        headers = {"Host": f"127.0.0.1:{self.port}", "Connection": "close"}
        body = None
        if payload is not None:
            body = json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
            headers["Origin"] = "http://" + headers["Host"]
            headers["Content-Type"] = "application/json"
            if pdf is not None:
                body = len(body).to_bytes(4, "big") + body + pdf
                headers["Content-Type"] = "application/octet-stream"
        http = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            http.request("GET" if body is None else "POST", path, body, headers)
            result = http.getresponse()
            if result.status not in {200, 400, 409, 413, 422, 500}:
                raise ReadingError(f"Unexpected local service (HTTP {result.status})")
            if result.length is None or not 0 < result.length <= 384 << 20:
                raise ReadingError("Unexpected reply length")
            data = json.loads(result.read(), object_pairs_hook=_unique)
            if not isinstance(data, dict):
                raise ReadingError("Malformed response")
            if "error" in data or result.status != 200:
                code = data.get("error")
                if code not in (
                    "verify",
                    "reader",
                    "input",
                    "size",
                    "expired",
                    "full",
                    "busy",
                ):
                    code = "unrecognized response"
                raise ReadingError(f"Local reader: {code}")
            return data
        except ConnectionRefusedError as exc:
            raise ReadingError(
                f"No local reader on {self.port}. Start ilm on this workstation."
            ) from exc
        finally:
            http.close()

    def capabilities(self):
        info = self._exchange("/room")
        if not isinstance(info.get("about"), dict) or not isinstance(
            info["about"].get("modes"), list
        ):
            raise ReadingError("Unexpected service")
        return info

    @property
    def can_follow(self):
        return self._ticket is not None

    def _turn(self, obj, pdf=None):
        self._ticket = None
        response = self._exchange("/book" if pdf else "/read", obj, pdf)
        try:
            reply = _checked(response)
            ticket = response.get("continuation")
            if ticket is not None and not re.fullmatch("[0-9a-f]{64}", ticket):
                raise ReadingError("Invalid continuation")
        except (KeyError, TypeError, ValueError) as exc:
            raise ReadingError("Could not verify the answer") from exc
        self._ticket = ticket
        return reply

    def receipt(self, document):
        """Read an image or EQP. Reply.record holds every exact site and field."""
        item = _item(document)
        if item["kind"] not in ("photo", "eqp"):
            raise ValueError("Choose a picture or positioned marks")
        return self._turn(dict(room="receipt", page=item))

    def ask(
        self,
        question,
        document=None,
        *,
        mode="auto",
        book=None,
        page=None,
        spread=None,
        compare_pages=False,
        edition=None,
        suggest=False,
        lines=False,
    ):
        if document is not None and book is not None:
            raise ValueError("Choose one document or library scope")
        obj = dict(room="new", question=_item(question), mode=mode)
        pdf = None
        scope = {}
        if isinstance(document, Reply) or (
            isinstance(document, Path) and document.is_dir()
        ):
            if page is not None or edition is not None:
                raise ValueError("The reading already specifies the sheet")
            scope["reference"] = _reference(document)
        elif document is not None:
            value = _load(document, 256 << 20)
            if isinstance(value, bytes) and value.startswith(b"%PDF-"):
                pdf = value
            else:
                obj["page"] = _item(value)
        if book is not None:
            scope["book"] = None if book == "*" else book
        if page is not None:
            if not isinstance(page, int) or isinstance(page, bool) or page < 1:
                raise ValueError("Page numbers start at one")
            scope["page"] = page
        if not isinstance(compare_pages, bool):
            raise ValueError("The page comparison switch takes true or false")
        if compare_pages:
            if (
                mode != "wide"
                or not book
                or book == "*"
                or page is not None
                or spread is not None
            ):
                raise ValueError(
                    "Compare pages with mode wide and one local book, without page numbers"
                )
            scope["compare"] = True
        if spread is not None:
            if page is not None or (pdf is None and book in (None, "*")):
                raise ValueError("Use a PDF or one volume and choose two pages")
            if isinstance(spread, str):
                if spread not in ("pair", "two") or pdf is None:
                    raise ValueError(
                        "Automatic spread search needs a PDF and a search method"
                    )
            elif not (
                isinstance(spread, (tuple, list))
                and len(spread) == 2
                and all(
                    isinstance(i, int) and not isinstance(i, bool) and i >= 1
                    for i in spread
                )
                and spread[0] != spread[1]
            ):
                raise ValueError("Use two different page numbers starting at one")
            scope["spread"] = spread
        if edition is not None:
            if document is not None or scope:
                raise ValueError("Edition already specifies a book")
            scope["edition"] = edition
        if (
            not isinstance(suggest, bool)
            or suggest
            and (mode not in ("entry", "date") or not edition)
        ):
            raise ValueError(
                "Use approximate matches with a printed dictionary and an edition"
            )
        if suggest:
            scope["suggest"] = True
        if not isinstance(lines, bool):
            raise ValueError("Expected a boolean camera switch")
        if lines:
            if mode != "study" or scope or "page" not in obj:
                raise ValueError("Use the line camera with a study document")
            scope["camera"] = "lines"
        if scope:
            obj["scope"] = scope
        return self._turn(obj, pdf)

    def follow(self, question):
        if not self._ticket:
            raise ReadingError("No active turn in this conversation")
        return self._turn(
            dict(room="follow", question=_item(question), continuation=self._ticket)
        )


def main(argv=None):
    import sys

    parser = argparse.ArgumentParser(
        prog="ilm-read",
        description="Read with the active local ilm session. A new request replaces the previous conversation on that server.",
    )
    parser.add_argument(
        "question", nargs="?", help="Text, or '-' to read from standard input"
    )
    parser.add_argument(
        "--ask-file",
        type=Path,
        help="A picture of the question, EQG stream or EQP page",
    )
    parser.add_argument("--ids", nargs="+", type=int, help="Native token IDs")
    parser.add_argument("--port", type=int, default=8269)
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per response")
    parser.add_argument(
        "--list", action="store_true", help="Show available books and reading modes"
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=(
            "auto",
            "discuss",
            "short",
            "wide",
            "guided",
            "screenshot",
            "compose",
            "quote",
            "passage",
            "study",
            "receipt",
            "screen",
            "highlight",
            "navigate",
            "extract",
            "illustrate",
            "plates",
            "inquiry",
            "date",
            "entry",
            "form",
        ),
    )
    doc = parser.add_mutually_exclusive_group()
    doc.add_argument(
        "--document",
        type=Path,
        help="PDF, picture, UTF-8 .txt, EQG, EQP or saved dictionary reply folder",
    )
    doc.add_argument("--passage", help="Print a source passage as glyphs")
    doc.add_argument(
        "--book", help="A library name or '*' to search all installed books"
    )
    doc.add_argument("--edition", help="Dictionary or historical edition")
    parser.add_argument(
        "--lines",
        action="store_true",
        help="Read a clear English screenshot with --mode study on an --all server",
    )
    parser.add_argument(
        "--suggest",
        action="store_true",
        help="Request an approximate English entry or date",
    )
    pages = parser.add_mutually_exclusive_group()
    pages.add_argument(
        "--compare-pages",
        action="store_true",
        help="Check up to five pages of one local --book before writing with --mode wide",
    )
    pages.add_argument(
        "--pages",
        type=int,
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Read two different numbered pages together in document order",
    )
    pages.add_argument(
        "--spread",
        choices=("two", "pair"),
        help="Experimental PDF search for two sheets by separate ranks or joint direction",
    )
    pages.add_argument(
        "--page", type=int, help="Select a numbered PDF page, starting at one"
    )
    parser.add_argument(
        "--follow",
        action="append",
        default=[],
        metavar="QUESTION",
        help="Ask another question on the same page. Repeat in conversation order.",
    )
    parser.add_argument(
        "--follow-file",
        dest="follow",
        action="append",
        metavar="IMAGE",
        type=Path,
        help="Follow up with a PNG or EQG question. May be interleaved with --follow.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New directory for the transcript, images and EQG streams",
    )
    args = parser.parse_args(argv)
    try:
        reader = Reader(args.port, args.timeout)
        if args.list:
            info = reader.capabilities()
            print(
                json.dumps(
                    {
                        k: info[k]
                        for k in (
                            "books",
                            "fields",
                            "editions",
                            "semantic",
                            "plates",
                            "inquiry",
                            "compose",
                            "quote",
                            "passage",
                            "study",
                            "line_camera",
                            "receipt",
                            "screen",
                            "highlight",
                            "navigate",
                            "search_pdf",
                            "spread",
                            "compare_pages",
                            "screenshot",
                            "forms",
                        )
                        if k in info
                    }
                    | dict(
                        modes=info["about"]["modes"],
                        writer=bool(info["about"].get("writer")),
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        supplied = [
            k for k in (args.question, args.ask_file, args.ids) if k is not None
        ]
        if args.mode == "receipt":
            if (
                supplied
                or args.document is None
                or args.follow
                or args.lines
                or args.suggest
                or args.page is not None
                or args.pages
                or args.spread
                or args.compare_pages
            ):
                parser.error(
                    "Use --mode receipt --document IMAGE with no question or page number"
                )
            q = None
        elif len(supplied) != 1:
            parser.error("Give one question as text, --ask-file or --ids")
        else:
            q = supplied[0]
        if q == "-":
            q = sys.stdin.read(8193)
        if args.out:
            if args.out.exists() or args.out.is_symlink():
                raise FileExistsError("Choose a new directory for the answers")
            if not args.out.parent.is_dir():
                raise FileNotFoundError("The parent output directory does not exist")
        success = True
        for i, question in enumerate([q, *args.follow]):
            reply = (
                reader.follow(question)
                if i
                else reader.receipt(args.document)
                if args.mode == "receipt"
                else reader.ask(
                    q,
                    args.passage if args.passage is not None else args.document,
                    mode=args.mode,
                    book=args.book,
                    page=args.page,
                    spread=args.pages or args.spread,
                    compare_pages=args.compare_pages,
                    edition=args.edition,
                    suggest=args.suggest,
                    lines=args.lines,
                )
            )
            out = {}
            if args.out:
                folder = args.out
                if args.follow:
                    if not i:
                        folder.mkdir(mode=0o700)
                    folder = folder / f"{i+1:02}"
                out = dict(path=str(reply.save(folder)))
            print(
                json.dumps(
                    dict(turn=i + 1, **reply.summary(), **out),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                flush=True,
            )
            if not reply.complete:
                success = False
                if not reader.can_follow:
                    break
        return 0 if success else 3
    except (OSError, ValueError, HTTPException, ReadingError) as exc:
        print(f"ilm-read: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
