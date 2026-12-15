"""Freeze a separately screened translation panel, without a model call."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys
import tarfile
from time import perf_counter
import numpy as np
import pyarrow.parquet as pq
from research import (
    ilm_external_overlap as search,
    stream_reply_roster as old,
    stream_reply_illustrations as art,
)
from research import native_midpoint_data as panel
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.native_copy_data import PRIOR
from research.vision_paths import raw_root

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/feedback/external")
LOCAL = Path(".local/stream-v1/ilm/external")
PLAN = PUBLIC / "protocol.md"
MANIFEST = PUBLIC / "selection.json"
REGISTERED = "42d8b47f97fd6f0c3c274e92ad5bee5893ce7c665c17c2635a50c31b5f54161c"
LANG = ("en", "zh")
CORPORA = ("opus", "flores")
FIELDS = ("prompts", "references", "origins", "proof")
K = 128
CAP = 192
BIND = (
    Path(__file__),
    Path(search.__file__),
    search.CPP,
    Path(search.prior.__file__),
    Path(art.__file__),
    Path(old.__file__),
    *search.old.BOUND,
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def resources():
    return [raw_root() / "opus100-en-zh/test.parquet", raw_root() / "flores101/flores101_dataset.tar.gz"]


def avoid():
    source, balanced, base = [
        read(p)
        for p in (
            panel.PARALLEL / "data.json",
            panel.PUBLIC / "data.json",
            Path("evidence/native-glyph-v1/transfer-reservation.json"),
        )
    ]
    stale = {
        "parallel": (panel.PRIOR / "held.json", source["files"]["held.json"]),
        "balanced": (panel.WORK / "held.json", balanced["panel"]),
        "transfer": (panel.RUN / "transfer.json", base["roster"]),
    }
    pins = {}
    used = set()
    for name, (path, pin) in stale.items():
        assert sha(path) == pin
        pairs = read(path)
        if name == "transfer":
            pairs = pairs["translations"]
        used.update(panel.norm(r[k]) for r in pairs for k in LANG)
        pins[name] = dict(sha=pin, pairs=len(pairs))
    scanned = {}
    raw_train = raw_root() / "opus100-en-zh/train.parquet"
    for block in pq.ParquetFile(raw_train).iter_batches(batch_size=1024):
        for record in block.to_pylist():
            a, b = (record["translation"][k].strip() for k in LANG)
            scanned.setdefault(digest(a.casefold() + "\n" + b), (a, b))
        if len(scanned) > 50000:
            break
    vision = read(Path("evidence/multimodal/data.json"))
    for split in ("train", "validation", "test"):
        spec = vision[split]
        path = Path(".local/multimodal") / (split + ".jsonl")
        assert sha(path) == spec["sha256"]
        n = 0
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                r = json.loads(line)
                if r["task"] == "translation":
                    assert r["prompt"].split("\n", 1)[0] in {"Translate into English.", "请翻译成中文。"}
                    if "\n" in r["prompt"]:
                        used.add(panel.norm(r["prompt"].split("\n", 1)[1]))
                    else:
                        assert split == "train" and r["source_form"] == "printed_sentence"
                        a, b = scanned[r["group"]]
                        assert r["answer"] in (a, b)
                        used.update(map(panel.norm, (a, b)))
                    used.add(panel.norm(r["answer"]))
                    n += 1
        assert n == spec["domains"]["translation"]
        pins[split] = dict(sha=spec["sha256"], pairs=n)
    return used, pins


def raw():
    opus, flores = resources()
    data = pq.read_table(opus).to_pylist()
    pairs = [(r["translation"]["en"], r["translation"]["zh"]) for r in data]
    with tarfile.open(flores) as archive:

        def lines(code):
            return (
                archive.extractfile("flores101_dataset/devtest/" + code + ".devtest")
                .read()
                .decode()
                .splitlines()
            )

        dev = list(zip(lines("eng"), lines("zho_simpl"), strict=True))
    return dict(opus=pairs, flores=dev)


def chat(text, language, tok):
    turn = old.translation(text, language)
    ids, lost = old.chat_ids(turn, tok, "native", CAP)
    if lost or len(turn) + 4 > 4096:
        return None
    return dict(prompt=turn, tokens=ids)


def candidates(blocked, corpora):
    pool = []
    report = {}
    tok = old.native_codec()
    for tag in CORPORA:
        counts = Counter()
        for j, (a, b) in enumerate(corpora[tag]):
            if not re.search("[A-Za-z]", a) or not re.search("[\u3400-\u9fff]", b):
                counts["script"] += 1
            elif min(map(lambda s: len(search.retained(s)), (a, b))) < 8 or max(len(a), len(b)) > 191:
                counts["width"] += 1
            elif blocked.intersection((panel.norm(a), panel.norm(b))):
                counts["earlier"] += 1
            elif None in (chat(b, "en", tok), chat(a, "zh", tok)):
                counts["clipped"] += 1
            else:
                key = panel.source_id(tag, j, a, b)
                rank = digest("print-transfer/604230/" + key)
                pool.append(dict(en=a, zh=b, corpus=tag, index=j, key=key, rank=rank))
                counts["screen"] += 1
        assert sum(counts.values()) == len(corpora[tag])
        report[tag] = dict(counts)
    return pool, report


def illustrated(texts):
    """Check the full printed request and reply fields; separate every unnamed photograph."""
    sys.path.insert(0, str(PRIOR / "deps"))
    import ahocorasick

    table = {}
    for j, text in enumerate(texts):
        for x in search.parts(text):
            table.setdefault("".join(map(chr, x)), set()).add(j)
    machine = ahocorasick.Automaton()
    for k, v in table.items():
        machine.add_word(k, tuple(v))
    machine.make_automaton()
    hits = set()
    reader, rows, _ = art.load()
    count = 0
    cells = 0
    private = set(map(int, reader.targets))
    for row in rows:
        a, b = reader.reference(row)
        for field in (a[2:-2], b[:-1]):
            text = "".join(chr(c) if c not in private else "\0" for c in field)
            encoded = "".join(
                chr(search.old.panel.retain(c)) if c != "\0" else "|" for c in text
            ).replace("\0", "")
            for _, owners in machine.iter(encoded):
                hits.update(owners)
            cells += len(field)
            count += 1
    assert count == 2 * 129440
    return hits, dict(rows=len(rows), fields=count, cells=cells, matches=len(hits), source=art.ORIGINAL)


def bindings(previous):
    raw = {k: sha(f) for k, f in zip(CORPORA, resources(), strict=True)}
    assert raw == read(panel.PARALLEL / "data.json")["external"]["raw"]
    assert sha(PLAN) == REGISTERED
    return dict(
        plan=REGISTERED,
        raw=raw,
        previous=previous,
        program={str(Path(p).resolve().relative_to(Path.cwd())): sha(p) for p in BIND},
        assistant=search.prior.d.SOURCE,
        pretrain=search.old.ARCHIVE,
        illustrated=art.ORIGINAL,
    )


def screen(pool):
    p = search.prior
    scan = search.old
    base = [r[k] for r in pool for k in LANG]
    art_hits, art_info = illustrated(base)
    print("printed article screen", art_info, flush=True)
    book = p.d.strict()
    rows = p.d.original.rows("fit", book)
    info = scan.pages.authenticated(scan.ARCHIVE)
    omitted = read(scan.pages.DROPPED)
    assert sha(scan.pages.DROPPED) == info["bindings"][str(scan.pages.DROPPED)]
    codec, _ = scan.pages.lexicon()
    assert codec.sha == book["alphabet"]
    pools = scan.pages.reader(codec, "fit")
    n = len(base)
    texts = base + scan.probes(codec, pools, omitted) + [p.probe(rows, book, codec)]
    engine = search.Screen(texts)
    positive = np.zeros(n, dtype=bool)
    positive[list(art_hits)] = True
    stats = dict(illustrations=art_info, binary=engine.code, needles=len(engine.owners))
    t = perf_counter()
    dialogs, old_hits, proof = p.dialogue(book, rows, codec, pools.header, engine, texts)
    positive |= old_hits[:n]
    stats["dialogue"] = dict(**dialogs, positive=int(old_hits[:n].sum()), seconds=perf_counter() - t)
    print("dialogue", stats["dialogue"]["totals"], int(positive.sum()), flush=True)
    examples = {"illustrations": sorted(art_hits), "dialogues": proof}
    pages = {}
    for j, group in enumerate(scan.pages.GROUPS):
        t = perf_counter()
        tallies, hits = engine.run(pools, j, omitted[group])
        verify = engine.confirm(codec, pools.inputs[j], hits, texts)
        assert len(verify) == int((hits[:, 0] > 0).sum()) and hits[n + j, 0] > 0
        truth = info["fit"]["groups"][group]
        assert all(tallies[k] == truth[k] for k in ("records", "glyphs"))
        good = hits[:n, 0] > 0
        positive |= good
        examples["page/" + group] = verify
        pages[group] = dict(**tallies, positive=int(good.sum()), seconds=perf_counter() - t)
        print("corpus", group, tallies["records"], int(positive.sum()), flush=True)
    stats["pretraining"] = pages
    return stats, examples, positive.reshape(-1, 2)


def select(pool, positive, blocked):
    # A single fixed rank; no held meaning or mode selection.
    stats = {}
    roster = []
    seen = set(blocked)
    for name in CORPORA:
        stats[name] = Counter()
        rows = sorted(
            (i for i, r in enumerate(pool) if r["corpus"] == name), key=lambda i: pool[i]["rank"]
        )
        for i in rows:
            a, b = map(bool, positive[i])
            r = pool[i]
            vals = set(map(panel.norm, (r["en"], r["zh"])))
            if a or b:
                k = "hit_both" if a and b else "hit_en" if a else "hit_zh"
            elif seen.intersection(vals) or len(vals) < 2:
                k = "repeated"
            elif stats[name]["selected"] >= K:
                k = "cap"
            else:
                k = "selected"
                seen.update(vals)
                roster.append(r)
            stats[name][k] += 1
        assert sum(stats[name].values()) == len(rows)
    return roster, stats


def materialize(roster):
    tok = old.native_codec()
    prompts = []
    refs = []
    for row in roster:
        for lang, other in (("en", "zh"), ("zh", "en")):
            rid = digest("send/" + row["key"] + "/" + lang)
            prompts.append(dict(id=rid, **chat(row[other], lang, tok)))
            refs.append(
                dict(id=rid, key=row["key"], corpus=row["corpus"], direction=lang, answer=row[lang])
            )
    assert len({p["id"] for p in prompts}) == len(prompts)
    return prompts, refs


def inputs(pin):
    if not __debug__ or sha(MANIFEST) != pin:
        raise ValueError("Verify panel before generating")
    item = read(MANIFEST)
    if item["bindings"]["plan"] != REGISTERED or item["bindings"]["program"][
        str(Path(__file__).resolve().relative_to(Path.cwd()))
    ] != sha(Path(__file__)):
        raise ValueError("Different panel implementation")
    assert item["bindings"]["program"][str(Path(old.__file__).resolve().relative_to(Path.cwd()))] == sha(
        Path(old.__file__)
    )
    file = LOCAL / "prompts.json"
    assert sha(file) == item["files"]["prompts"]
    queries = read(file)
    assert len(queries) == 2 * item["pairs"] and all(
        set(r) == {"id", "prompt", "tokens"} for r in queries
    )
    return queries


def main():
    t = perf_counter()
    root = cpu()
    if MANIFEST.exists() or LOCAL.exists():
        raise FileExistsError(LOCAL)
    earlier, pins = avoid()
    b = bindings(pins)
    pool, stats = candidates(earlier, raw())
    print("reserved pool", stats, flush=True)
    corpus, witnesses, positive = screen(pool)
    roster, choice = select(pool, positive, earlier)
    prompts, refs = materialize(roster)
    print("admission", choice, flush=True)
    assert b == bindings(avoid()[1])
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL.parent) as temp:
        dest = Path(temp) / "assets"
        dest.mkdir()
        stored = {}
        for k, rows in zip(
            FIELDS,
            (prompts, refs, roster, dict(witnesses=witnesses, hits=positive.tolist())),
            strict=True,
        ):
            f = dest / (k + ".json")
            write(f, rows)
            stored[k] = sha(f)
        cost = receipt(root, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 3600
        dest.rename(LOCAL)
        write(
            MANIFEST,
            dict(
                bindings=b,
                eligibility=stats,
                corpus=corpus,
                files=stored,
                selection=choice,
                pairs=len(roster),
                qualified=all(sum(r["corpus"] == k for r in roster) >= 64 for k in CORPORA),
                cost=cost,
            ),
        )
        print(sha(MANIFEST), cost)


if __name__ == "__main__":
    main()
