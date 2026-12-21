"""Content-addressed examples for the one-card lesson interface.

Every reference is relative to the JSONL file. Only file identities and order
are retained between updates. Never put a passage string in the manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from . import lesson, reading

TEXT = {"question", "answer", "page_text"}
FILES = {"question_image", "page", "answer_glyphs"}
MAX_LINE = 1 << 17
MAX_FILE = 32 << 20


def digest(value):
    return sha256(value).hexdigest()


def identifier(meta):
    return digest(
        json.dumps(
            meta,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def unambiguous(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Repeated lesson field")
    return obj


def parse(raw):
    if not raw.strip() or len(raw) > MAX_LINE:
        raise ValueError("Expected a nonempty JSON line under 128 KiB")
    data = json.loads(raw, object_pairs_hook=unambiguous)
    if (
        not isinstance(data, dict)
        or "question" not in data
        or set(data) - (TEXT | FILES | {"phrase"})
    ):
        raise ValueError("Use the documented question, page, answer and phrase fields")
    for keys in (("answer", "answer_glyphs"), ("page", "page_text")):
        n = sum(k in data for k in keys)
        if n > 1 or (n < 1 and keys[0] == "answer"):
            raise ValueError("Use exactly one answer and at most one page")
    for key in data.keys() & (TEXT | FILES):
        v = data[key]
        if not isinstance(v, str) or not v.strip() or len(v) > 8192 or "\x00" in v:
            raise ValueError(f"Invalid {key}")
        if key in FILES:
            p = Path(v)
            if (
                p.is_absolute()
                or ".." in p.parts
                or (key == "answer_glyphs" and p.suffix.lower() != ".eqg")
            ):
                raise ValueError("Use relative file paths and .eqg for saved answers")
    flag = data.get("phrase", False)
    if not isinstance(flag, bool) or (
        flag and (not ({"page", "page_text"} & data.keys()) or "question_image" in data)
    ):
        raise ValueError("phrase needs a page and a question to typeset")
    return data


def read(root, path):
    file = (root / path).resolve(strict=True)
    if (
        not file.is_relative_to(root)
        or not file.is_file()
        or not 0 < file.stat().st_size <= MAX_FILE
    ):
        raise ValueError("Supply a nonempty local file up to 32 MiB")
    return file.read_bytes()


def decode(path, blob):
    if path.lower().endswith(".eqg"):
        return reading.opaque(blob)
    return blob


@dataclass(frozen=True)
class Row:
    offset: int
    length: int
    line: str
    files: dict[str, str]


class Source:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.root = self.path.parent
        self.rows = []
        with self.path.open("rb") as fd:
            while True:
                pos = fd.tell()
                raw = fd.readline(MAX_LINE + 1)
                if not raw:
                    break
                try:
                    data = parse(raw)
                    files = {
                        key: digest(read(self.root, data[key]))
                        for key in sorted(FILES & data.keys())
                    }
                except Exception as err:
                    raise ValueError(
                        f"Invalid training source at line {len(self.rows)+1}"
                    ) from err
                self.rows.append(Row(pos, len(raw), digest(raw), files))
        if not self.rows:
            raise ValueError("Empty lesson collection")
        self.identity = identifier([[x.line, x.files] for x in self.rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with self.path.open("rb") as fd:
            fd.seek(row.offset)
            raw = fd.read(row.length)
        if digest(raw) != row.line:
            raise ValueError("Lesson changed after indexing")
        data = parse(raw)
        for key, want in row.files.items():
            blob = read(self.root, data[key])
            if digest(blob) != want:
                raise ValueError("Picture changed after indexing")
            data[key] = decode(data[key], blob)
        if "answer_glyphs" in data:
            text = reading.take(data.pop("answer_glyphs")).spelling()
            if text is None:
                raise ValueError(
                    "No exact writing path to this answer. Supply a typed reply."
                )
            data["answer"] = text
        if "question_image" in data:
            data["pictured"] = data.pop("question_image")
        if "page_text" in data:
            data["page"] = data.pop("page_text")
        return data

    def examples(self, reader, indices):
        for i in indices:
            try:
                prepared = lesson.make(reader, **self[i])
            except Exception as err:
                raise ValueError(f"Cannot prepare lesson {i+1}") from err
            yield prepared
            del prepared
