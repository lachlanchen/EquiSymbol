"""Reserve bilingual development articles; generate and compare stopped, uncued answers."""
import argparse
from collections import Counter, defaultdict
import fcntl
import gzip
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
import os
from pathlib import Path
import resource
import sys
import time
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer

from research.native_copy_data import (
    PRIOR, PUBLIC as OLD, RUN, TOKENIZER, WORK as COPY, distinct_answers, norm,
    questions, read, reading_request, screen, sha, source_file, user_prefix, write,
)
from research.public_qa_score import grade
from research.vision_paths import ilm_root

OUT = Path("evidence/native-grounded-v1/reading")
WORK = RUN / "grounded-reading"
PARENT = "f7ce6494cd6907b65d86ef8ccd2a96dde48bfa470550133f3e5bb4dbbda9d341"
MLQA = "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8"
LIMIT = 64
VIEWS = ("original", "exchanged")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)



def extra_docs(corpus, names, load, fields):
    """Reject train/DEV near-duplicates before accepting document-level families."""
    sys.path.insert(0, str(PRIOR/"deps"))
    import ahocorasick
    dev, train = (load(WORK/name)["data"] for name in names)
    key = "caseid" if corpus == "cjrc" else "id"
    check(all(len(d["paragraphs"]) == 1 for d in dev+train), "Unexpected source structure")
    check(len({str(d[key]) for d in dev}) == len(dev), "Repeated development document")
    old_ids = {str(d[key]) for d in train}
    old_headings = {p["casename"] for d in train for p in d["paragraphs"] if "casename" in p}
    texts = [norm(d["paragraphs"][0]["context"]) for d in dev]
    # All exact duplicates and any shared 47-character normalized run are detected.
    parts = defaultdict(set)
    for i,t in enumerate(texts):
        for start in range(0, max(1,len(t)-31), 16):
            parts[t[start:start+32]].add(i)
    machine = ahocorasick.Automaton()
    for part, indices in parts.items():
        if part:
            machine.add_word(part, indices)
    machine.make_automaton()
    excluded = set()
    for d in train:
        p = d["paragraphs"][0]
        fields.add(norm(p["context"]))
        fields.update(norm(q["question"]) for q in p["qas"])
        for _, found in machine.iter(norm(p["context"])):
            excluded.update(found)
    for i,t in enumerate(texts):
        for _, found in machine.iter(t):
            others = found-{i}
            if others:
                excluded.update(others)
                excluded.add(i)
    out = []
    for i, d in enumerate(dev):
        p = d["paragraphs"][0]
        cause = p.get("casename")
        if i in excluded or str(d[key]) in old_ids or (cause is not None and cause in old_headings):
            continue
        # The legal heading denotes a cause of action. One page per new heading
        # is stricter than one per case. The medical edition uses placeholder titles.
        title = cause if cause is not None else "CMedMRC-" + str(d[key])
        qas = [dict(q, id=corpus+"/"+str(q["id"])) for q in p["qas"] if str(q.get("is_impossible", False)).lower()=="false"]
        out.append(dict(title=title, paragraphs=[dict(context=p["context"], qas=qas)]))
    print(corpus, "development documents", len(dev), "after exposure/near-duplicate exclusions", len(out), flush=True)
    return out


def source_history():
    """Explicit old source rosters; map previous IDs back to complete official articles."""
    root = ilm_root()
    pins = {}
    titles, fields, ids = set(), set(), set()

    def checked_json(path):
        pins[os.path.relpath(path)] = sha(path)
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in path.open()]
        return read(path)

    def collect(obj, field=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                collect(value, key)
        elif isinstance(obj, list):
            for value in obj:
                collect(value, field)
        elif isinstance(obj, str):
            if field in ("title", "article", "article_title"):
                titles.add(norm(obj))
            elif field in ("context", "page", "passage", "question", "p", "q", "original_question",
                           "original_context", "prompt", "blocks", "en", "zh"):
                fields.add(norm(obj))
                if field == "prompt":
                    fields.update(norm(line) for line in obj.splitlines())
            elif field in ("address", "id", "key", "source_id", "ids", "questions", "dev", "group"):
                ids.add(obj.split("/")[-1])

    # Held outputs that identify the English originals by question ID or title.
    previous = [COPY / "held.json", Path("evidence/reading/squad.json"), Path("evidence/span/squad.json"),
                Path("evidence/bounded/sources.json"), Path("evidence/span/tydi.json"),
                Path("evidence/bounded/tydi.json"), Path("evidence/constrained/tydi.json")]
    vision = Path(".local/multimodal")
    previous += [vision / path for path in (
        "paired-reading/test.json", "paired-reading/train.json", "paired-reading/calibration.json",
        "grounded-page-stage/.local/multimodal/assessment/articles.json",
        "grounded-page-stage/.local/multimodal/assessment/natural.json",
        "page-utility/test.json", "page-utility/fit.json", "page-utility/calibration.json",
        "long-vision-v1/development.json", "long-vision-v1/review/rows.json")]
    archive = root / "artifacts"
    previous += [archive / path for path in (
        "question_evidence_transfer_v1/mlqa.json", "directional_reading_v1/confirmation.json",
        "optical_competition_v1/confirmation.json", "role_binding_v1/training.jsonl",
        "role_binding_v1/held.jsonl", "role_binding_v1/transfer_questions.json",
        "visual_cursor_v1/held.json", "span_list_v1/fresh.json",
        "interval_teacher_v1/pairs_train.jsonl", "interval_teacher_v1/pairs_dev.jsonl")]
    for folder in ("span_choice_v1", "span_list_screened_v1"):
        previous.extend(archive / folder / name for name in ("train.json", "validation.json", "fresh.json"))
    previous += list(sorted((root / "data/visual_qa/cmrc2018_short").glob("*.jsonl")))
    for path in previous:
        collect(checked_json(path))

    def exclude_docs(docs):
        for d in docs:
            titles.add(norm(d["title"]))
            for p in d["paragraphs"]:
                fields.add(norm(p["context"]))
                fields.update(norm(q["question"]) for q in p["qas"])
                ids.update(q["id"] for q in p["qas"])

    for lang in ("en", "zh"):
        exclude_docs(checked_json(source_file(lang, "train"))["data"])
        exclude_docs(checked_json(PRIOR / f"raw/xquad.{lang}.json")["data"])
    # The English SQuAD development title universe was exhausted by the earlier span test.
    exclude_docs(checked_json(source_file("en", "dev"))["data"])
    docs = {"cmrc-zh": checked_json(source_file("zh", "dev"))["data"]}
    drcd = root / "data/raw/drcd"
    exclude_docs(checked_json(drcd/"DRCD_training.json")["data"])
    guard_path = root / "scripts/span_reservation.py"
    spec = spec_from_file_location("span_guard", guard_path)
    guard = module_from_spec(spec)
    spec.loader.exec_module(guard)
    protected = guard.Reservation()
    pins["span_reservation.py"] = sha(guard_path)
    pins["span_reservation/report.json"] = sha(guard.POOL.parent/"report.json")
    # This recorded development bank was used by the traditional passage comparison.
    ids.update(checked_json(root/"data/traditional_passage_evidence_v1/development/question_ids.json"))
    dev = checked_json(drcd/"DRCD_dev.json")["data"]
    docs["drcd-zh"] = [dict(d, paragraphs=list(protected.filter_development([d]))) for d in dev]
    titles.update(norm(d["title"]) for d in dev if guard.normalized(d["title"]) in protected.titles)
    # Use script-normalized title aliases for exclusions. Model input remains the publisher text.
    title_forms = {guard.normalized(t) for t in titles}
    titles.update(norm(d["title"]) for d in dev if guard.normalized(norm(d["title"])) in title_forms)
    mlqa = root / "data/raw/mlqa/MLQA_V1.zip"
    pins["MLQA_V1.zip"] = sha(mlqa)
    check(pins["MLQA_V1.zip"] == MLQA, "MLQA source archive changed")
    with ZipFile(mlqa) as z:
        def members(split, context, question):
            name = f"MLQA_V1/{split}/{split}-context-{context}-question-{question}.json"
            raw = z.read(name)
            pins[name] = hashlib.sha256(raw).hexdigest()
            return json.loads(raw)["data"]
        docs["mlqa-en"] = members("dev", "en", "en")
        docs["mlqa-zh"] = members("dev", "zh", "zh")
        # Bind titles for historical test IDs and cross-language development questions.
        for d in members("test", "en", "en") + members("test", "zh", "zh"):
            if any(q["id"] in ids for p in d["paragraphs"] for q in p["qas"]):
                titles.add(norm(d["title"]))
        for d in members("dev", "zh", "en"):
            if any(q["id"] in ids for p in d["paragraphs"] for q in p["qas"]):
                ids.update(q["id"] for p in d["paragraphs"] for q in p["qas"])
    # The earlier CMRC experiment tested every renderable official paragraph.
    # Reconstruct its exact exclusion, retaining the 12 previously unrenderable pages.
    from fontTools.ttLib import TTFont
    from PIL import Image, ImageDraw, ImageFont
    import unicodedata
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    pins["NotoSansCJK-Regular.ttc"] = sha(font_path)
    font = ImageFont.truetype(str(font_path), 26, index=2)
    with TTFont(font_path, fontNumber=2) as face:
        cover = set(face.getBestCmap())
    from functools import lru_cache
    @lru_cache(None)
    def renderable(c):
        if c.isspace() or unicodedata.category(c) == "Cf":
            return True
        if ord(c) not in cover:
            return False
        im = Image.new("L",(32,32),255)
        draw = ImageDraw.Draw(im)
        draw.text(((32-draw.textlength(c,font=font))/2,26),c,fill=0,font=font,anchor="ls")
        return im.getextrema()[0] < 128
    cmrc_seen = 0
    for d in docs["cmrc-zh"]:
        for p in d["paragraphs"]:
            if all(map(renderable, p["context"])):
                cmrc_seen += 1
                titles.add(norm(d["title"]))
    historical = checked_json(archive/"paired_passage_reader_v1/official_v2/result.json")
    check(historical["passages"] == cmrc_seen == 836, "Original CMRC enrollment mismatch")
    for corpus, files in [("cjrc",("cjrc-dev.json","cjrc-train.json")),("cmedmrc",("dxyDev.json","dxyTrain.json"))]:
        docs[corpus+"-zh"] = extra_docs(corpus, files, checked_json, fields)
    for articles in docs.values():
        for d in articles:
            if any(norm(p["context"]) in fields or any(q["id"] in ids for q in p["qas"]) for p in d["paragraphs"]):
                titles.add(norm(d["title"]))
    # Connect the encyclopedia titles by shared parallel QA IDs. Each component
    # is one sampling unit across both languages, including spelling variants.
    roots = {}
    def find(title):
        roots.setdefault(title, title)
        while title != roots[title]:
            roots[title] = roots[roots[title]]
            title = roots[title]
        return title
    seen_ids = {}
    for articles in docs.values():
        for d in articles:
            title = norm(d["title"])
            find(title)
            for p in d["paragraphs"]:
                for q in p["qas"]:
                    other = seen_ids.setdefault(q["id"], title)
                    roots[find(title)] = find(other)
    families = {t: find(t) for t in roots}
    return docs, {families.get(t,t) for t in titles}, fields, ids, pins, families


def prepare():
    manifest = OUT / "manifest.json"
    if manifest.exists():
        panel()
        return
    tok = Tokenizer.from_file(str(TOKENIZER))
    docs, titles, fields, ids, pins, families = source_history()
    old = read(OLD / "data.json")
    for name, expected in old["files"].items():
        check(sha(COPY / name) == expected, "Original native reading inputs changed")
    pool, counts = [], {}
    for corpus, articles in docs.items():
        lang = corpus.split("-")[1]
        for d in articles:
            if not norm(d["title"]) or families[norm(d["title"])] in titles:
                continue
            for p in d["paragraphs"]:
                passage = p["context"]
                if norm(passage) in fields:
                    continue
                # Only authentic answer_start offsets, retaining every valid official variant.
                qas = [q for q in p["qas"] if q["id"] not in ids and norm(q["question"]) not in fields
                       and all(str(a["answer_start"]).isdecimal() and a["text"] and passage[int(a["answer_start"]):int(a["answer_start"])+len(a["text"])] == a["text"]
                               for a in q["answers"])]
                qs = sorted((q for q, _, _ in questions(dict(context=passage, qas=qas), lang, tok)),
                            key=lambda q: (digest(q["question"]), q["id"]))
                pair = next((ab for ab in combinations(qs, 2)
                             if norm(ab[0]["question"]) != norm(ab[1]["question"]) and distinct_answers(*ab)), None)
                if pair:
                    pool.append(dict(lang=lang, corpus=corpus, family=families[norm(d["title"])], article=d["title"], key=digest(passage), passage=passage,
                                     tokens=len(tok.encode(passage, add_special_tokens=False).ids), questions=pair))
        counts[corpus] = dict(official_titles=len({norm(d["title"]) for d in articles}),
                            title_clean=sum(families[t] not in titles for t in {norm(d["title"]) for d in articles}),
                            eligible_titles=len({norm(r["article"]) for r in pool if r["corpus"] == corpus}))
    print("Before training-text screen", counts, flush=True)
    excluded, seen_counts, hits = screen(pool, tok)
    # Independently search the native QA fit windows in both languages.
    import ahocorasick  # installed by the shared exposure screen
    machine = ahocorasick.Automaton()
    patterns = defaultdict(set)
    for r in pool:
        for s in [r["passage"], *(q["question"] for q in r["questions"])]:
            patterns[norm(s)].add(r["key"])
    for s, keys in patterns.items():
        machine.add_word(s, keys)
    machine.make_automaton()
    memory = np.memmap(COPY / "train.u16", dtype="<u2", mode="r")
    windows = read(COPY / "train.json")
    natural = set()
    for off, prefix, answer, _ in windows:
        record = tok.decode(memory[off:off+prefix+answer].tolist(), skip_special_tokens=False)
        for _, matches in machine.iter(norm(record)):
            natural.update(matches)
    excluded.update(natural)
    hits["natural_training"] = len(natural)
    seen_counts["natural_training"] = len(windows)
    # A known exposure on any candidate page excludes its entire article.
    denied = {r["family"] for r in pool if r["key"] in excluded}
    selected, used, seen = [], set(), set()
    for lang in ("zh", "en"):
        n = 0
        for r in sorted((r for r in pool if r["lang"] == lang), key=lambda r: ({"cmrc-zh":0, "mlqa-zh":1, "drcd-zh":2, "cjrc-zh":3, "cmedmrc-zh":4, "mlqa-en":0}[r["corpus"]], r["key"], r["article"])):
            family = r["family"]
            texts = {norm(r["passage"]), *(norm(q["question"]) for q in r["questions"])}
            if family in denied | used or seen & texts:
                continue
            selected.append(r)
            used.add(family)
            seen.update(texts)
            n += 1
            if n == 32:
                break
        for corpus in counts:
            counts[corpus]["selected"] = sum(r["corpus"] == corpus for r in selected)
        check(n >= 2, f"Insufficient {lang} families to exchange passages")
    selected.sort(key=lambda r: (r["lang"], r["key"]))
    for r in selected:
        gold = [norm(a) for q in r["questions"] for a in q["answers"]]
        choices = [s for s in selected if s["lang"] == r["lang"] and s["key"] != r["key"]
                   and all(a not in norm(s["passage"]) for a in gold)
                   and all(len(user_prefix(tok, reading_request(s["passage"], q["question"], r["lang"]))) <= 448
                           for q in r["questions"])]
        donor = min(choices, key=lambda s: (abs(s["tokens"] - r["tokens"]), s["key"]))
        r["donor"] = donor["key"]
        r["donor_tokens"] = donor["tokens"]
    write(WORK / "panel.json", selected)
    cases = [dict(lang=r["lang"], corpus=r["corpus"], family=r["family"], article=r["article"], source=r["key"], donor=r["donor"],
                  tokens=r["tokens"], donor_tokens=r["donor_tokens"],
                  questions=[dict(id=q["id"], question=digest(q["question"]), answers=[digest(a) for a in q["answers"]])
                             for q in r["questions"]]) for r in selected]
    write(manifest, dict(cases=cases, files=pins, counts=counts, input_counts=seen_counts, exposure_hits=hits,
                         panel=sha(WORK/"panel.json"), tokenizer=sha(TOKENIZER), prior_data=sha(OLD/"data.json"),
                         parent=PARENT, decoder=sha(Path("radial/native_decode.py")), scorer=sha(Path("research/public_qa_score.py")),
                         protocol=sha(OUT.parent/"protocol.md"), limit=LIMIT, bootstrap=dict(seed=612133, draws=10000)))
    print("Reserved", counts, sha(manifest), flush=True)


def panel():
    m = read(OUT / "manifest.json")
    check(sha(WORK/"panel.json") == m["panel"] and sha(TOKENIZER) == m["tokenizer"], "Reserved inputs changed")
    check(sha(Path("radial/native_decode.py")) == m["decoder"] and m["limit"] == LIMIT, "Registered decoder changed")
    data = read(WORK/"panel.json")
    check(len(data) == len(m["cases"]), "Reservation length mismatch")
    for r, c in zip(data, m["cases"]):
        check((r["lang"], r["article"], digest(r["passage"]), r["key"], r["donor"]) ==
              (c["lang"], c["article"], c["source"], c["source"], c["donor"]), "Source or donor mismatch")
        check(c["questions"] == [dict(id=q["id"], question=digest(q["question"]), answers=[digest(a) for a in q["answers"]])
                                  for q in r["questions"]], "Question or references mismatch")
    return data


def requests(data):
    lookup = {r["key"]: r for r in data}
    for r in data:
        for view in VIEWS:
            source = r if view == "original" else lookup[r["donor"]]
            for q in r["questions"]:
                prompt = reading_request(source["passage"], q["question"], r["lang"])
                yield dict(key=r["key"], lang=r["lang"], id=q["id"], view=view, source=source["key"],
                           request_sha256=digest(prompt)), prompt


def rows(arm):
    path = WORK / (arm + ".answers.jsonl.gz")
    receipt = read(OUT / (arm + ".json"))
    check(sha(path) == receipt["answers"] and receipt["manifest"] == sha(OUT/"manifest.json"), "Arm binding changed")
    records = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    expected = list(requests(panel()))
    check(len(records) == len(expected) == receipt["rows"], "Incomplete answer archive")
    for row, (source, _) in zip(records, expected):
        check(all(row[k] == v for k, v in source.items()), "Wrong answer order or request")
    return records


def emit(arm, pin):
    import torch
    from radial.native_chat import restore
    from radial.native_decode import generate_cached

    data = panel()
    folder = RUN / ("balanced" if arm == "parent" else "grounded") / "terminal"
    check(pin == sha(folder/"model.safetensors") == read(folder/"release.json")["weights"], "Incorrect model pin")
    if arm == "parent":
        check(pin == PARENT, "Incorrect balanced parent")
    else:
        check(read(OUT/"parent.json")["weights"] == PARENT and len(rows("parent")) == len(data)*4,
              "Balanced parent incomplete")
    record = OUT/(arm+".json")
    if record.exists():
        check(read(record)["weights"] == pin, "Different arm already sealed")
        rows(arm)
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    work = WORK/(arm+".jsonl")
    registration = dict(manifest=sha(OUT/"manifest.json"), weights=pin, release=sha(folder/"release.json"), limit=LIMIT)
    start = WORK/(arm+"-start.json")
    if start.exists():
        check(read(start) == registration, "Resume binding differs")
    else:
        check(not work.exists(), "Unbound partial outputs")
        write(start, registration)
    then = time.monotonic()
    model, tok, _ = restore(folder)
    check(next(model.parameters()).device.type == "cpu", "CPU evaluation required")
    restored = time.monotonic() - then
    previous = [json.loads(line) for line in work.open()] if work.exists() else []
    n = 0
    with work.open("a", buffering=1) as stream:
        for n, (address, prompt) in enumerate(requests(data), 1):
            if n <= len(previous):
                check(all(previous[n-1][k] == v for k,v in address.items()), "Wrong partial answer order")
                continue
            t = time.monotonic()
            reply, _ = generate_cached(model, tok, [("user", prompt)], None, LIMIT)
            result = dict(**address, ids=reply["ids"], text=reply["text"], stop=reply["stop"],
                          seconds=time.monotonic()-t)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if n % 32 == 0:
                print(arm, n, "/", len(data)*4, flush=True)
    check(n == 4*len(data) and len(previous) <= n, "Incomplete generation")
    dest = WORK/(arm+".answers.jsonl.gz")
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(work.read_bytes(), mtime=0))
    tmp.replace(dest)
    write(record, dict(**registration, answers=sha(dest), rows=n, restore_seconds=restored,
                       generation_seconds=sum(json.loads(line)["seconds"] for line in work.open()),
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       threads=torch.get_num_threads(), cpus=sorted(os.sched_getaffinity(0)),
                       invocation=os.environ.get("INVOCATION_ID"), torch_version=torch.__version__, evaluator=sha(Path(__file__))))
    rows(arm)
    print("sealed", arm, sha(record), flush=True)


def ledger(data, arm):
    predictions = {(r["id"],r["view"]):r for r in rows(arm)}
    result = {}
    for r in data:
        by_view = {}
        votes = {}
        for view in VIEWS:
            votes[view] = []
            for q in r["questions"]:
                y = predictions[q["id"],view]
                g = grade(dict(task="reading", reply=y["text"], stop=y["stop"]), q["answers"])
                votes[view].append(dict(exact=int(g["hit"]), f1=g["character_f1"], eos=int(y["stop"]=="eos")))
            v = votes[view]
            by_view[view] = dict(exact=sum(x["exact"] for x in v)/2, f1=sum(x["f1"] for x in v)/2,
                                 eos=sum(x["eos"] for x in v)/2, both=int(all(x["exact"] for x in v)))
        grounded = [x["exact"] and not y["exact"] for x, y in zip(votes["original"], votes["exchanged"])]
        by_view["grounded"] = dict(exact=sum(grounded)/2, both=int(all(grounded)))
        result[r["key"]] = dict(views=by_view, questions=votes)
    return result


def difference(a, b, draws):
    result = {}
    for k in a[0]:
        delta = np.array([x[k]-y[k] for x,y in zip(a,b)], dtype=float)
        result[k] = dict(delta=float(delta.mean()), ci95=np.quantile(delta[draws].mean(1), [.025,.975]).tolist())
    return result


def score(final):
    check(read(OUT/"manifest.json")["scorer"] == sha(Path("research/public_qa_score.py")), "Scorer changed")
    data = panel()
    names = ("parent","candidate") if final else ("parent",)
    results = {name:ledger(data,name) for name in names}
    subsets = {label:[r for r in data if label in (r["lang"],r["corpus"])]
               for label in sorted({r[k] for r in data for k in ("lang","corpus")})}
    groups = {}
    for group, cases in subsets.items():
        n = len(cases)
        draws = np.random.default_rng(612133).integers(n, size=(10000,n))
        arms, measurements = {}, {}
        for name in names:
            v = {view:[results[name][r["key"]]["views"][view] for r in cases] for view in (*VIEWS,"grounded")}
            measures = {view:dict(articles=n, questions=2*n, **{
                k:float(np.mean([x[k] for x in records])) if k=="f1" else
                  int(sum(x[k] for x in records)*(1 if k=="both" else 2))
                for k in records[0]}) for view, records in v.items()}
            measures["original_minus_exchanged"] = difference(v["original"],v["exchanged"],draws)
            arms[name] = measures
            measurements[name] = v
        groups[group] = dict(arms=arms)
        if final:
            groups[group]["candidate_minus_parent"] = {
                view:difference(measurements["candidate"][view], measurements["parent"][view], draws)
                for view in (*VIEWS,"grounded")}
            examples = {}
            for r in cases:
                for i, q in enumerate(r["questions"]):
                    orig, swap = [results["candidate"][r["key"]]["questions"][view][i]["exact"] for view in VIEWS]
                    before = results["parent"][r["key"]]["questions"]["original"][i]["exact"]
                    flags = dict(gain=orig and not before, grounded_gain=orig and not before and not swap,
                                 loss=before and not orig, miss=not orig)
                    for kind, active in flags.items():
                        if active and kind not in examples:
                            examples[kind] = dict(source=r["key"], id=q["id"], article=r["article"], corpus=r["corpus"])
            groups[group]["first"] = examples
    filename = "result.json" if final else "parent-scores.json"
    wave = {name:sha(OUT/(name+".json")) for name in names}
    write(OUT/filename, dict(manifest=sha(OUT/"manifest.json"), arms=wave, groups=groups,
                             coverage={lang:len(subsets.get(lang, []))>=16 for lang in ("en","zh")}))
    if final:
        questions_by_id = {q["id"]:q for r in data for q in r["questions"]}
        outputs = {name:{(y["id"], y["view"]):y for y in rows(name)} for name in names}
        examples = defaultdict(dict)
        for group, summary in groups.items():
            for kind, address in summary["first"].items():
                q = questions_by_id[address["id"]]
                replies = {arm:{view:records[q["id"],view] for view in VIEWS}
                           for arm,records in outputs.items()}
                examples[group][kind] = dict(address, question=q["question"], references=q["answers"], replies=replies)
        write(WORK/"first-examples.json", examples)
    print(filename, sha(OUT/filename), {g:groups[g]["arms"][names[-1]]["original"] for g in ("en","zh")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","parent","candidate","score"))
    parser.add_argument("--sha")
    args = parser.parse_args()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    check(len(os.sched_getaffinity(0)) <= 2 and (cg/"memory.swap.max").read_text().strip() == "0"
          and int((cg/"memory.max").read_text()) <= 3*1024**3 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "Run in the registered CPU-only cgroup")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            prepare()
        elif args.action == "score":
            score(True)
        else:
            if args.action == "candidate" and not args.sha:
                parser.error("candidate requires the external --sha")
            emit(args.action, args.sha or PARENT)
            score(args.action == "candidate")


if __name__ == "__main__":
    main()
