"""Reconstruct the rank directly from the bank and replay the fitted print reader on CPU."""

from collections import defaultdict, Counter
import hashlib
from math import prod
from pathlib import Path
import sys
from time import perf_counter
import struct
import numpy as np
import torch

from research import measure_ilm_choices as measure, recount_ilm_external as count
from research.stream_legend import sha, read, write

audit = measure.test
gen = audit.gen
OUT = audit.PUBLIC / "verification.json"


def direct(ink, document, choices, ids, classes, key):
    magic, mode, n, root, pics = struct.unpack("<4sBI32s32s", document[:73])
    assert magic == b"EQC1" and n == len(ink) and pics.hex() == ink.fingerprint and root == key
    assert hashlib.blake2s(document[:-16], digest_size=16).digest() == document[-16:]
    k = 73
    mask_bytes = 0
    if mode == 2:
        mask_bytes = (n + 7) // 8
        selected = int.from_bytes(document[k : k + mask_bytes], "little")
        assert 0 < selected < 2**n - 1
        k += mask_bytes
    else:
        assert mode == 0 or (mode == 1 and n)
        selected = 0 if mode == 1 else 2**n - 1
    multiplicity = []
    number = 0
    for i in reversed(range(n)):
        if (selected >> i) & 1:
            labels = classes[gen.record.read_bytes(ink.cells[i])]
            value = choices[i]
            number = number * len(labels) + labels.index(value)
            multiplicity.append(len(labels))
        else:
            assert choices[i] is None
    need = (prod(multiplicity) - 1).bit_length()
    assert number.to_bytes((need + 7) // 8, "little") == document[k:-16]
    assert ids == dict(
        total_bytes=len(document),
        cells=n,
        selected=len(multiplicity),
        ambiguous=sum(x > 1 for x in multiplicity),
        choice_bits=need,
        occupancy_bytes=mask_bytes,
    )


def host(archive, pen):
    key = hashlib.sha256(b"ordered-glyph-bank/1")
    classes = defaultdict(list)
    digits = []
    for j, v in enumerate(pen.labels):
        t = pen.ink[j].numpy().tobytes()
        classes[t].append(j)
        key.update(struct.pack("<I", len(v.encode())) + v.encode())
        rgba = bytes(b for y in t for b in (255 - y, 255 - y, 255 - y, 255))
        key.update(hashlib.sha256(struct.pack("<II", 16, 16) + rgba).digest())
        u = ord(v) - (2048 if ord(v) >= 57344 else 0)
        head, low = divmod(u, 64)
        high, middle = divmod(head, 96)
        digits.append((high, 181 + middle, 277 + low))
    assert key.hexdigest() == archive["bank"]
    index = torch.tensor(digits).T.contiguous()
    proposals = torch.from_numpy(np.load(audit.LOCAL / "marks.npy", allow_pickle=False))
    stored = torch.from_numpy(np.load(audit.LOCAL / "scores.npy", allow_pickle=False))
    drift = 0.0
    outcome = []
    reference = []
    for j in range(0, len(proposals), 128):
        value = proposals[j : j + 128].float() / 255
        logits = pen.readout.net(value)
        frozen = stored[j : j + 128]
        drift = max(drift, float((logits - frozen).abs().max()))

        def classify(x):
            a, b, c = (x.index_select(1, u) for u in index)
            table = (a + b) + c
            mx, y = table.max(1)
            return list(zip(y.tolist(), (mx[:, None] == table).sum(1).tolist(), strict=True))

        reference.extend(classify(frozen))
        outcome.extend(classify(logits))
    return (
        classes,
        key.digest(),
        iter(reference),
        dict(
            fit_logit_values=int(stored.numel()),
            max_abs=drift,
            changed=int(sum(a[0] != b[0] for a, b in zip(reference, outcome, strict=True))),
            changed_ties=int(sum(a[1] != b[1] for a, b in zip(reference, outcome, strict=True))),
        ),
    )


def paired(rows, prior):
    n = len(rows)
    for k in ("learned", "recorded", "inverse"):
        for metric, value in prior["scores"][k].items():
            total = sum(x[k][metric] for x in rows)
            if metric in ("chrf", "ended_chrf", "wrong", "ended_wrong", "delta"):
                total = total / n
            count.compare(float(total), value)
    rng = np.random.default_rng(604230)
    boot = rng.integers(0, n, size=(10000, n))
    mult = np.array([np.bincount(v, minlength=n) for v in boot], dtype=float)
    intervals = {}
    for k in ("learned", "inverse", "exchanged"):
        b = np.array(
            [r[k]["ended_chrf"] if k != "exchanged" else r["recorded"]["ended_wrong"] for r in rows]
        )
        d = np.array([r["recorded"]["ended_chrf"] for r in rows]) - b
        values = np.sort(mult @ d / n)

        def quantile(t):
            i = int(t)
            return float(values[i] + (t - i) * (values[i + 1] - values[i]))

        intervals[k] = dict(lo=quantile(9999 * 0.025), hi=quantile(9999 * 0.975), delta=float(d.mean()))
        count.compare(intervals[k], {x: prior["compared"][k][x] for x in intervals[k]})
    return all(intervals[k]["lo"] > 0 for k in ["learned", "inverse"])


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    if not __debug__ or sha(measure.OUT) != pin or OUT.exists():
        raise ValueError("Verify result")
    root = gen.registry
    cpu = root.cpu()
    result = read(measure.OUT)
    assert result["code"] == sha(Path(measure.__file__))
    archive, q = audit.verify(result["freeze"])
    pen = gen.redraw.FeedbackPen()
    groups, digest, sequence, recomputed = host(archive, pen)
    ledger = gen.load_rows(measure.DETAIL, result["ledger"])
    records = gen.load_rows(audit.LOCAL / "rows.jsonl.gz", archive["files"]["rows.jsonl.gz"])
    codec = gen.tokens.vocabulary()
    alphabet = gen.tokens.lexicon()
    refs = read(root.LOCAL / "references.json")
    assert sha(root.LOCAL / "references.json") == read(root.MANIFEST)["files"]["references"]
    performance = defaultdict(list)
    total = Counter()
    for j, (input, record, observed, meta, gold) in enumerate(
        zip(q, audit.records(), ledger, records, refs, strict=True)
    ):
        assert input["id"] == record["id"] == observed["id"] == meta["id"] == gold["id"]
        page = gen.page(input).page
        out = gen.record.read(page, record["reply"])
        direct(out.cells, bytes.fromhex(meta["pack"]), meta["selected"], meta["size"], groups, digest)
        names = []
        idx = iter(zip(meta["selected"], out.cells.cells, strict=True))
        ties = []
        for e in out.decisions.events:
            if e.verb == gen.record.DRAW:
                address, glyph = next(idx)
                pre, tie = next(sequence)
                ties.append(tie)
                assert (
                    pre == address
                    and gen.record.read_bytes(glyph) == e.ink == pen.ink[pre].numpy().tobytes()
                )
                names.append(pen.labels[pre])
            elif e.verb == gen.record.LIFT:
                for pos in range(e.begin, e.end + 1):
                    address, glyph = next(idx)
                    assert address is None and page.positions[pos] == glyph
                    names.append(alphabet.known(glyph) or "\ufffc")
        assert next(idx, None) is None and ties == meta["ties"]
        text = "".join(names)
        assert (
            observed["candidate"]["text"] == text.strip()
            and hashlib.sha256(text.encode()).hexdigest() == observed["text_sha256"]
        )
        assert codec.decode(codec.encode(text)) == text
        key = gold["corpus"] + "_" + gold["direction"]
        block = [r for r in refs if (r["corpus"], r["direction"]) == (gold["corpus"], gold["direction"])]
        other = block[(len(performance[key]) + 1) % len(block)]
        grade = count.check_truth(observed["candidate"], gold["answer"], other["answer"])
        count.compare(grade, observed["recorded"])
        total.update(observed["events"])
        performance[key].append(dict(observed, recorded=grade))
    assert next(sequence, None) is None and dict(total) == result["totals"]
    quality = [paired(group, result["groups"][k]) for k, group in performance.items()]
    assert len(quality) == 4 and all(quality) == result["decision"]["quality"]
    used = root.receipt(cpu, t)
    assert used["seconds"] < 3600 and not used["swap_bytes"]
    write(
        OUT,
        dict(
            result=pin,
            replay=sha(Path(__file__)),
            cost=used,
            decision=result["decision"],
            host=recomputed,
            recovered_rows=len(refs),
            checks=len(pen.labels) * total["selected"],
            intervals=len(quality) * 3,
            totals=dict(total),
        ),
    )
    print(sha(OUT), used, recomputed)


if __name__ == "__main__":
    main(*sys.argv[1:])
