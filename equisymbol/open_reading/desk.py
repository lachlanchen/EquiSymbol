"""Build a bilingual reader which runs entirely in the tab."""

from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

DIR = Path("equisymbol/open_reading")
FILES = [DIR / ("desk" + k) for k in (".py", ".css", ".html", ".js", "-worker.js")]


def document(spec, engine: bytes, examples, notices):
    def put(payload):
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        )

    def read(k):
        return (DIR / ("desk" + k)).read_text()

    assert spec["file"] == "read-" + spec["sha"][:16] + ".eqm"
    assert set(examples) == {"en", "zh"}
    assert all(set(x) == {"page", "question"} for x in examples.values())
    assert all(
        value.startswith(b"\x89PNG\r\n\x1a\n")
        for x in examples.values()
        for value in x.values()
    )
    photos = {
        lang: {name: b64encode(v).decode() for name, v in group.items()}
        for lang, group in examples.items()
    }
    script = (
        read(".js")
        .replace("SIGNED_FILE_HERE", put(spec))
        .replace("DEMONSTRATIONS_HERE", put(photos))
    )
    worker = engine.decode() + "\n" + read("-worker.js")
    for block in (worker, script):
        assert (
            "\r" not in block
            and "</script" not in block.lower()
            and "<!--" not in block
        )
    content = read(".html")
    replacements = dict(
        ENGINE=worker,
        SCRIPT=script,
        SCRIPT_HASH=b64encode(sha256(script.encode()).digest()).decode(),
        CSS=read(".css"),
        CREDIT=escape(notices),
        ID=spec["sha"][:10],
    )
    for key, value in replacements.items():
        tag = "%%" + key + "%%"
        assert content.count(tag) == 1
        content = content.replace(tag, value)
    assert not re.search("%%[A-Z_]+%%", content)
    return content.encode()
