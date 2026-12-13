"""Prepare anonymous visual challenges. No coordinates or target text in predictor files."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import tempfile
import time
import sys
import numpy as np
from radial.stream_entry_pixels import BOLD, OTHER, FORMS, typeset, photo
from radial.stream_sign_readings import native
from radial.stream_exchange import dumps
from radial.stream_dictionary import ink_query
from research.stream_legend import read, sha, write
from research.stream_entry_inventory import PUBLIC
from research.reserve_stream_entries import SUBSET, RESERVE
from research.emit_stream_inline import cpu, receipt
from research.prepare_stream_entry_fit import TEACH, PLAN

REQUEST = PUBLIC / "challenge.json"
INBOX = SUBSET / "challenge"
HELD = ("dev", "test")


def query(word, mode, joint):
    if mode == "type":
        return word
    if mode == "photo":
        return photo(word)
    if mode == "stream":
        return dumps(joint.encode(typeset(word, separated=True)))
    raise ValueError("Request format")


def pack(part, roster, joint, place):
    orders = []
    fields = []
    truth = {}
    metrics = Counter()
    rng = np.random.default_rng(73156)
    for page_no, p in enumerate(roster):
        items = [
            (i, r, modal, h)
            for i, r in enumerate(p["rows"])
            for modal in FORMS
            for h in ("present", "missing")
        ]
        rng.shuffle(items)
        ids = []
        for i, r, mode, h in items:
            w = r["word"] if h == "present" else r["missing"]["word"]
            val = query(w, mode, joint)
            raw = val.encode("utf8") if isinstance(val, str) else val
            field = ink_query(val, joint)
            uid = sha256(rng.bytes(32) + field.tobytes() + raw).hexdigest()
            assert uid not in truth
            ids.append(uid)
            truth[uid] = dict(page=page_no, row=i, method=mode, case=h, input=sha256(raw).hexdigest())
            fields.append(field)
            metrics[mode + "_" + h] += 1
        orders.append(dict(book=p["book"], page=p["page"], pixels=p["pixels"], ids=ids))
    path = place / part
    path.mkdir()
    write(path / "scans.json", orders)
    np.save(path / "requests.npy", np.stack(fields), allow_pickle=False)
    write(path / "key.json", truth)
    files = {f.name: sha(f) for f in sorted(path.iterdir())}
    return dict(pages=len(roster), requests=len(fields), conditions=metrics, files=files)


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if not __debug__ or sha(TEACH) != pin or REQUEST.exists() or INBOX.exists():
        raise ValueError("Check bindings")
    source = read(TEACH)
    assert sha(RESERVE) == source["reservation"] and sha(PLAN) == source["policy"]
    assert source["held_face"] == sha(OTHER) and source["faces"][BOLD.name] == sha(BOLD)
    assert sha(Path("radial/stream_entry_pixels.py")) == source["pixels"]
    reserve = read(RESERVE)
    joint = native()
    receipt_row = dict(
        teaching=pin,
        selection=source["reservation"],
        rules=source["policy"],
        alphabet=joint.vocab,
        code={
            s: sha(s)
            for s in (
                "research/questions_stream_entry.py",
                "radial/stream_dictionary.py",
                "radial/stream_entry_pixels.py",
                "radial/stream_entry_vision.py",
                "radial/stream_exchange.py",
                "radial/stream_tape.py",
                "radial/stream_sign_readings.py",
            )
        },
    )
    with tempfile.TemporaryDirectory(dir=SUBSET) as w:
        place = Path(w)
        for part in HELD:
            f = SUBSET / (part + ".json")
            assert sha(f) == reserve["ledgers"][part]
            info = pack(part, read(f), joint, place)
            receipt_row[part] = info
            print(part, info["pages"], info["requests"], flush=True)
        place.rename(INBOX)
    write(REQUEST, {**receipt_row, "cost": receipt(cg, start)})


if __name__ == "__main__":
    main(sys.argv[1])
