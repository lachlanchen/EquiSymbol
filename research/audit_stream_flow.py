"""Independent cross-checks from ordered sources through pixels, prompts and output words."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.stream_exchange import loads
from radial.stream_vision import image_from
from research import grade_stream_flow as grade
from research import audit_stream_reading_transfer as audit
from research.prepare_stream_paper_questions import editions
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows

out = grade.out
base = out.base
HERE = "research/audit_stream_flow.py"
RECOUNT = base.PUBLIC / "recount.json"


def pages(gold, report):
    keys = set()
    bodies = set()
    for m in load_rows(base.SOURCE / "prepared.jsonl.gz", report["files"]["prepared.jsonl.gz"]):
        assert m["identity"] not in keys and m["body"] not in bodies
        keys.add(m["identity"])
        bodies.add(m["body"])
    assert len(keys) == len(bodies) == report["training"]["documents"]
    faces = {}
    observed = read(base.SOURCE / "images.json")
    multi = Counter()
    groups = {}
    with ZipFile(base.SOURCE / "images.zip") as store:
        for rid, (item, address) in enumerate(zip(gold, observed, strict=True)):
            assert item["id"] == rid == address["id"]
            k = item["collection"]
            if k not in groups:
                groups[k] = base.Corpus(k, "dev")
            ident, ref = groups[k].get(item["index"], 480)
            assert ident == item["identity"] and ref == item["text"]
            check = sha256("".join(ref.split()).casefold().encode()).hexdigest()
            assert ident not in keys and check not in bodies and check == item["body"]
            keys.add(ident)
            bodies.add(check)
            multi[k] += int("\n" in ref)
            face = (item["font"], item["size"])
            if face not in faces:
                faces[face] = base.Press(*face)
            gray, rows = faces[face].print(ref, item["seed"])
            assert list(map(list, rows)) == item["lines"]
            pieces = []
            for size, linebreak in rows:
                pieces.append(ref[:size] + linebreak)
                ref = ref[size + len(linebreak) :]
            assert not ref and "".join(pieces) == item["text"]
            for version, blob in zip(("clean", "noisy"), editions(gray), strict=True):
                name = address["images"][version]
                assert sha256(blob).hexdigest() == name and blob == store.read(name)
    assert sum(multi.values()) == report["held"]["multi"]
    return dict(distinct=len(gold), multi=dict(multi), checked_images=2 * len(gold), fit_repeats=0)


def prompt_check(entries, sources, requests, replies, joint, codec):
    expected = {}
    number = 0
    for v, input_row in zip(entries, sources, strict=True):
        for name, text in v["versions"].items():
            for j, q in enumerate(input_row["questions"]):
                request = out.old.inputs.parallel.reading(text, q, input_row["lang"])
                prompt, lost = out.old.inputs.parallel.chat_ids(request, codec, "native", 48)
                key = sha256(np.asarray(prompt, dtype="<i4").tobytes()).hexdigest()
                assert expected.setdefault(key, prompt) == prompt
                assert requests[number] == dict(
                    id=input_row["key"],
                    arm=input_row["style"] + "-" + name,
                    number=j,
                    task="read",
                    lost=lost,
                    answer=key,
                )
                number += 1
    assert len(requests) == number == 5504 and len(replies) == len(expected)
    cells = 0
    wires = set()
    with ZipFile(out.ROOT / "pixels.zip") as archive:
        for r in replies:
            assert r["prompt"] == expected.pop(r["key"])
            cells += out.prior.check_reply(archive, joint.alphabet, joint, r)
            wires.add(r["wire"])
        assert len(wires) == len(archive.namelist()) and not expected
    return dict(requests=number, calls=len(replies), cells=cells, wires=len(wires))


def pixels(items, joint):
    from types import SimpleNamespace
    from radial.stream_capture import upright
    from radial.stream_optical_words import recover

    inventory = (out.prior.FILES / "alphabet.txt").read_text()
    count = Counter()
    seen = set()
    with ZipFile(out.ROOT / "sources.zip") as cuts, ZipFile(base.SOURCE / "images.zip") as originals:
        for row in items:
            count["pages"] += 1
            if row["error"]:
                assert row["transcript"] == row["projected"] == "" and not row["layout"]
                count["failed"] += 1
            if "original" not in row:
                assert row["error"]
                continue
            src = row["original"]
            seen.add(src)
            payload = cuts.read(src)
            assert sha256(payload).hexdigest() == src
            seq = joint.read(loads(payload, joint)).cells
            assert seq.fingerprint == row["source_fp"]
            view = SimpleNamespace(deskew=row["deskew"], orientation=SimpleNamespace(turns=row["turns"]))
            plane = upright(image_from(originals.read(row["photo"])), view)
            assert list(plane.size) == row["size"]
            rect = []
            for glyph, (box, method, _, candidate, p) in zip(
                seq.cells, row["original_layout"], strict=True
            ):
                if box is None:
                    assert method == "layout"
                    count["layout"] += 1
                    rect.append(None)
                else:
                    assert plane.crop(box).tobytes() == glyph.rgba
                    count["crops"] += 1
                    rect.append(candidate)
            if row["error"] is None:
                assert row["layout"] == row["original_layout"]
                assert all(v is None or v == c for v, c in zip(rect, row["transcript"], strict=True))
                assert all(
                    a is not None or c in " \n" for a, c in zip(rect, row["transcript"], strict=True)
                )
                codes = b64decode(row["code"], validate=True)
                assert len(codes) == len(seq) * 4 and row["projected"] == "".join(
                    inventory[recover(codes[j : j + 4])] for j in range(0, len(codes), 4)
                )
        assert seen == set(cuts.namelist())
    return dict(count)


def aligned(asked, observations, bounds):
    n = 0
    certs = Counter()
    for witness, row in zip([*asked, *observations], bounds, strict=True):
        original = witness["transcript"]
        trace = witness["layout"]
        boundaries = {
            i
            for i, ((box, method, *_), c) in enumerate(zip(trace, original, strict=True))
            if method == "layout" and box is None and c == "\n"
        }
        assert (
            row["id"] == witness["key"]
            and row["photo"] == witness["photo"]
            and row["file"] == witness["file"]
        )
        claims = {b["at"]: b for b in row["decisions"]}
        assert len(claims) == len(row["decisions"]) and set(claims) == boundaries
        n += len(boundaries)
        for b in claims.values():
            p = b["distribution"]
            assert (
                len(p) == 3
                and min(p) >= 0
                and max(p) <= 1
                and abs(sum(p) - 1) < 2e-6
                and b["choice"] == p.index(max(p))
            )
            certs[str(b["choice"])] += 1
        for name, values in row["versions"].items():
            mode, sensor = name.split("-")
            base = original if sensor == "line" else witness["projected"]
            assert len(values) <= len(base)
            keep = []
            chunks = []
            for i, c in enumerate(base):
                if i in boundaries and mode != "camera":
                    decision = (
                        claims[i]["choice"] if mode == "learned" else (1 if mode == "space" else 2)
                    )
                    if decision == 2:
                        continue
                    chunks.append("\n "[decision])
                else:
                    chunks.append(c)
                keep.append(i)
            assert "".join(chunks) == values
            assert all(i in boundaries or base[i] == c for i, c in zip(keep, values, strict=True))
    return dict(cuts=n, decisions=dict(certs))


def intervals(delta, info, drift):
    # Pair before drawing. Use one count for both versions of a document.
    n = len(delta)
    d = np.array(delta, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(770806))
    picks = rng.choice(n, size=(10000, n))
    # Independent reduction and linear interpolation of the sorted bootstrap.
    scores = np.take(d, picks).sum(1) / n
    scores.sort()

    def quant(x):
        i = int(x)
        return scores[i] + (scores[i + 1] - scores[i]) * (x - i)

    reference = dict(
        delta=float(np.mean(d)),
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        interval=[float(quant(249.975)), float(quant(9749.025))],
    )
    # Different reduction orders can change the last binary digit of a
    # percentile. Compare each floating endpoint, retaining exact counts.
    def scalars(item):
        assert isinstance(item["interval"], list) and len(item["interval"]) == 2
        return dict(item, interval=dict(enumerate(item["interval"])))

    local = []
    audit.compare(scalars(reference), scalars(info), local)
    assert max(local) < 1e-14
    drift.extend(local)
    return 1


def audit_docs(data, refs, records, statement, drift):
    rows = {}
    for v in records:
        key = v["id"], v["style"], v["method"], v["sensor"]
        assert key not in rows
        rows[key] = v
    groups = defaultdict(dict)
    for page in data:
        key = page["id"]
        ref = refs[key]["text"]
        for name, text in page["versions"].items():
            method, sensor = name.split("-")
            record = rows.pop((key, page["style"], method, sensor))
            assert record["collection"] == refs[key]["collection"]
            diff = audit.edit(ref, text)
            assert diff == record["edits"] and record["chars"] == len(ref)
            assert record["cer"] == diff / len(ref) and record["correct"] == (ref == text)
            assert record["breaks"] == ref.count("\n") and record["returns"] == text.count("\n")
            # Same optimal alignment convention checked via the reference positions that are consumed.
            lost = sum(ref[i] == "\n" for op, i, _ in Levenshtein.editops(ref, text) if op != "insert")
            assert record["retained"] == record["breaks"] - lost
            bucket = groups[sensor, method]
            assert (key, page["style"]) not in bucket
            bucket[key, page["style"]] = record
    assert not rows
    ids = list(refs)
    count = 0
    for sensor in ("line", "field"):
        points = {}
        for mode in ("camera", "learned", "space", "join"):
            source = groups[sensor, mode]
            row = statement[sensor]["arms"][mode]
            points[mode] = np.array(
                [0.5 * (source[i, "clean"]["cer"] + source[i, "noisy"]["cer"]) for i in ids]
            )
            for version in ("clean", "noisy", "overall"):
                table = row[version] if version == "overall" else row["versions"][version]
                subset = [r for (_, v), r in source.items() if v == version or version == "overall"]
                assert len(subset) == table["n"]
                for name in ("edits", "chars", "correct", "retained", "breaks", "returns"):
                    assert sum(r[name] for r in subset) == table[name]
                audit.compare(table["edits"] / table["chars"], table["micro"], drift)
                audit.compare(sum(r["cer"] for r in subset) / len(subset), table["macro"], drift)
        for mode in ("camera", "space", "join"):
            count += intervals(
                points[mode] - points["learned"], statement[sensor]["reduction"][mode], drift
            )
    return count


def audit_replies(articles, records, rows, summary, drift):
    refs = audit.keyset(articles)
    source = {x["id"]: x for x in articles}
    replies = {a["key"]: a for a in records["replies"]}
    index = defaultdict(dict)
    for row, item in zip(rows, records["requests"], strict=True):
        a, b = audit.ballot(item, replies[item["answer"]], source[item["id"]], refs)
        audit.compare(a | b, row, drift)
        style, method, sensor = item["arm"].split("-")
        group = index[style, sensor, row["lang"], method]
        loc = row["id"], row["number"]
        assert loc not in group
        group[loc] = row
    count = 0
    for lang in ("en", "zh"):
        ids = [r["id"] for r in articles if r["task"] == "read" and r["lang"] == lang]
        for sensor in ("line", "field"):
            for version in ("clean", "noisy"):
                info = summary[sensor][version][lang]
                arrays = {}
                for m in ("camera", "join", "space", "learned"):
                    table = index[version, sensor, lang, m]
                    grid = np.array([[table[i, j]["exact"] for j in (0, 1)] for i in ids], int)
                    arrays[m] = grid
                    line = info["answers"][m]
                    assert (
                        line["n"] == grid.size == len(table)
                        and grid.sum() == line["exact"]
                        and np.prod(grid, axis=1).sum() == line["both"]
                    )
                    assert sum(v["eos"] for v in table.values()) == line["eos"]
                    assert sum(v["truncated"] for v in table.values()) == line["clipped"]
                    audit.compare(sum(v["f1"] for v in table.values()) / grid.size, line["f1"], drift)
                for m in ("camera", "join", "space"):
                    count += intervals(
                        (arrays["learned"] - arrays[m]).sum(1) * 0.5, info["change"][m], drift
                    )
                    count += intervals(
                        np.prod(arrays["learned"], axis=1) - np.prod(arrays[m], axis=1),
                        info["both"][m],
                        drift,
                    )
    return count


def verify(pin, score):
    begin = perf_counter()
    unit = cpu()
    if not __debug__ or RECOUNT.exists() or sha(grade.SCORE) != score:
        raise ValueError("Require external result before recount")
    result = read(grade.SCORE)
    assert (
        result["freeze"] == pin
        and result["script"] == sha(grade.HERE)
        and result["earlier"] == sha(grade.earlier.HERE)
    )
    manifest, asked, records = out.verify(pin)
    table = {
        k: list(load_rows(grade.FOLDER / (k + ".jsonl.gz"), stamp))
        for k, stamp in result["files"].items()
    }
    originals = grade.labels(manifest)
    _, articles, _, _, _ = out.prior.confirmed(out.ANONYMOUS, out.PROOF)
    codec, joint = out.old.lexicon()
    proofs = {}
    proofs["held"] = pages(originals, read(base.RECEIPT))
    print(proofs["held"], flush=True)
    proofs["optics"] = pixels(records["sources"], joint)
    print(proofs["optics"], flush=True)
    observations = records["boundaries"]
    proofs["cuts"] = aligned(asked, records["sources"], observations)
    proofs["call"] = prompt_check(
        observations[: len(asked)], asked, records["requests"], records["replies"], joint, codec
    )
    print(proofs["call"], flush=True)
    errors = []
    counts = audit_replies(articles, records, table["answers"], result["reading"], errors)
    counts += audit_docs(
        observations[len(asked) :],
        {v["id"]: v for v in originals},
        table["pages"],
        result["documents"],
        errors,
    )
    for lang in ("en", "zh"):
        labels = {
            v["id"]: dict(text=v["source"], collection=v["lang"])
            for v in articles
            if v["task"] == "read" and v["lang"] == lang
        }
        subset = [r for r in observations[: len(asked)] if r["id"] in labels]
        actual = [r for r in table["older"] if r["collection"] == lang]
        counts += audit_docs(subset, labels, actual, result["articles"][lang], errors)
    assert counts == 66
    d = all(v["interval"][0] > 0 for v in result["documents"]["line"]["reduction"].values())
    news = result["reading"]["line"]
    p = all(v["change"]["camera"]["interval"][0] > 0 for v in news["noisy"].values())
    loss = all(
        (r["answers"]["camera"]["exact"] - r["answers"]["learned"]["exact"]) * 50
        <= r["answers"]["learned"]["n"]
        for info in news.values()
        for r in info.values()
    )
    assert result["decision"] == dict(
        documents=d, damaged_answers=p, no_large_regression=loss, can_test_option=d and loss
    )
    assert sha(grade.SCORE) == score and sha(out.OUT) == pin
    write(
        RECOUNT,
        dict(
            freeze=pin,
            score=score,
            checks=proofs,
            intervals=counts,
            max_error=max(errors),
            script=sha(HERE),
            helper=sha(audit.__file__),
            cost=receipt(unit, begin),
        ),
    )
    print(sha(RECOUNT), counts, max(errors), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
