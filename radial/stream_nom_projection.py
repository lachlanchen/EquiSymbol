"""A removable Hán-Nôm reading ribbon. Keep each original image even beside a code."""

from __future__ import annotations
from dataclasses import dataclass
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import io
import numpy as np
import torch

from .stream_engine import HERE
from .stream_folio import Folio, png
from .stream_nom_reader import Index, Reader, reconstruct
from .stream_typebank import Matcher


PRIVATE = Path(".local/stream-v1/ancient/manuscripts/reading")
PUBLIC = Path("evidence/stream-v1/ancient/manuscripts/reading")
PRIOR = 21760


def checked(path, expected):
    raw = path.read_bytes()
    if not expected or sha256(raw).hexdigest() != expected:
        raise ValueError("unverified " + path.name)
    return raw


@dataclass
class Projection:
    reader: Reader
    alphabet: str
    selective: bool
    identity: str

    @classmethod
    def load(cls, recount, *, root=HERE):
        root = Path(root)
        folder = root / PUBLIC
        active = folder / "adaptation/confidence/verification.json"
        if active.is_file() and sha256(active.read_bytes()).hexdigest() == recount:
            from .stream_nom_confidence import calibrated

            return calibrated(cls, root, recount)
        first = folder / "recount.json"
        if first.is_file() and sha256(first.read_bytes()).hexdigest() == recount:
            verified = json.loads(checked(first, recount))
        else:
            from .stream_nom_learned import learned

            return learned(cls, root, recount)
        scores = json.loads(checked(folder / "result.json", verified["result"]))
        if (
            not verified["offer"]
            or not scores["decision"]["offer"]
            or verified["name"] != scores["decision"]["name"]
        ):
            raise ValueError("this release did not qualify for manuscript display")
        desk = json.loads(checked(folder / "freeze.json", verified["freeze"]))
        if scores["freeze"] != verified["freeze"] or scores["selection"] != desk["choice"]:
            raise ValueError("different page cohorts")
        plan = json.loads(checked(folder / "choice.json", desk["choice"]))
        return cls.restore(root, plan, desk, verified["name"], recount)

    @classmethod
    def restore(cls, root, plan, desk, selective, identity):
        base = root / PRIVATE
        keys = checked(base / "selected.npz", plan["codes"])
        with np.load(io.BytesIO(keys), allow_pickle=False) as data:
            letters = data["letters"].tobytes().decode("utf-8")
            vectors = reconstruct(torch.from_numpy(data["rows"]))
        if len(letters) != len(set(letters)) or vectors.shape != (len(letters), 128):
            raise ValueError("misaligned alphabet")
        bank = Index(vectors, PRIOR)
        winner = plan["policy"]["arm"]
        spec = desk["studies"][winner]
        if winner != desk["arm"] or spec["size"] != len(letters) or spec["sha"] != bank.bank.sha:
            raise ValueError("unexpected optical directions")
        matcher = Matcher.restore(
            base.parent.parent / "reading" / "reader.safetensors",
            plan["bindings"]["original"]["encoder"],
        )
        return cls(
            Reader(matcher, bank, spec["displacement"], spec["threshold"]), letters, selective, identity
        )

    def __call__(self, crops: Folio):
        d = self.reader.predict(crops)
        kept = self.reader.attach(crops, d, self.alphabet)
        forced = self.reader.attach(crops, d, self.alphabet, hide_uncertain=False)
        return dict(
            source=crops.fingerprint,
            release=self.identity,
            alphabet=len(self.alphabet),
            rows=list(d.rows),
            addresses=b64encode(d.packet).decode("ascii"),
            bank=d.bank,
            first=list(d.cosines),
            margin=list(d.leads),
            mask=list(d.accepted),
            allow_selective=self.selective,
            suggested=[c.suggested for c in kept.cells],
            candidates=[c.suggested for c in forced.cells],
        )


def html(crops: Folio, record, *, lang="zh"):
    """Static, self-contained local document. No transcript can cover a pixel."""
    if lang not in ("zh", "en") or crops.fingerprint != record["source"]:
        raise ValueError("use the original stream and a supported interface language")
    en = lang == "en"
    title = "Original marks and proposed readings" if en else "原字形与候选字码"
    hint = (
        "All text is a model guess. A line marks a withheld label. Hover for the Unicode value. This document contains the original crops."
        if en
        else "字码是模型猜测。横线表示暂不注字。悬停可查看 Unicode。此文件含本页原始裁图。"
    )
    show = "Show readings" if en else "显示候选字码"
    more = "Include uncertain guesses" if en else "也显示低置信度候选"
    chunks = [
        f"""<!doctype html><html lang="{lang}"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>{title}</title><style>
body{{max-width:75rem;margin:auto;padding:2em 4%;background:#f9f8f4;color:#213c34;font-family:system-ui,sans-serif}}
h1{{font-size:1.45rem}}label{{margin-right:1.5rem}}input{{accent-color:#175643}}
main{{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:2em auto}}
figure{{display:grid;gap:0;margin:0;padding:3px;background:white;border:1px solid #d9dfd7;text-align:center}}
img{{width:3.25rem;height:3.25rem;object-fit:contain}}figcaption{{font:1.25rem/1.6 Georgia,serif}}
#word:not(:checked)~main figcaption,#weak:not(:checked)~main .unsure span,#weak:checked~main .unsure i{{display:none}}
.unsure{{color:#a94825}}small{{font:10px monospace;color:#64746c}}
</style><h1>{title}</h1><p>{hint}</p>
<input type="checkbox" id="word" {'checked' if record['allow_selective'] else ''}><label for="word">{show}</label>
<input type="checkbox" id="weak"><label for="weak">{more}</label><main>"""
    ]
    for i, (g, c, kept) in enumerate(
        zip(crops.cells, record["candidates"], record["mask"], strict=True), 1
    ):
        if not isinstance(c, str) or len(c) != 1:
            raise ValueError("one proposed code per cell")
        src = b64encode(png(g.original())).decode("ascii")
        tag = f'<span title="U+{ord(c):04X}">{escape(c)}</span>'
        text = tag if kept else "<i>–</i>" + tag
        chunks.append(
            f'<figure><small>{i}</small><img alt="{i}" src="data:image/png;base64,{src}"><figcaption class="{"ok" if kept else "unsure"}">{text}</figcaption></figure>'
        )
    chunks.append("</main></html>")
    return "".join(chunks).encode()
