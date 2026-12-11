"""Compare the terminal grounded decoder with its released midpoint on fixed panels."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFont
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from radial.native_glyph import codec
from research.assess_native_parallel import general_retention, scores
from research.native_glyph_data import OCR_PROMPT, PUBLIC, RUN, TEXT, read, sha
from research.native_parallel_data import prompt
from research.native_transfer import FAMILY, edit_cost, grade, serif

OUT = Path("evidence/native-grounded-v1/retention")
BALANCED = Path("evidence/native-balanced-v1")
REG = OUT / "registration.json"
REG_SHA = "9bb1242ab4bf7520d3f8e08fb6e150d5a1870c295f028e0059b57b8587db769c"
VIEWS = ("duan_full", "duan_partial")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def limits():
    # Check the actual worker rather than relying on launch environment values.
    path = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    memory = (path / "memory.max").read_text().strip()
    swap = (path / "memory.swap.max").read_text().strip()
    cpus = sorted(os.sched_getaffinity(0))
    check(len(cpus) == 1 and memory.isdecimal() and int(memory) <= 3 * 1024**3
          and swap == "0" and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "Run on one pinned CPU with MemoryMax<=3G, MemorySwapMax=0 and CUDA_VISIBLE_DEVICES empty")
    return path, dict(cpus=cpus, memory_max=int(memory), swap_max=int(swap),
                      cpu_max=(path / "cpu.max").read_text().strip())


def visual_requests(panel):
    numbers = panel["numbers"]
    for i, number in enumerate(numbers):
        yield "unseen_font", dict(target=number, other=numbers[(i + 1) % len(numbers)]), OCR_PROMPT, serif(number, i), 12
    for entry in panel["characters"]:
        for view in VIEWS:
            with Image.open(entry[view]) as im:
                yield view, entry, entry["prompt"], im, 96


def visual_grade(task, source, reply):
    if task == "unseen_font":
        n = source["target"]
        return dict(target=n, matched=reply["text"] == n and reply["stop"] == "eos",
                    exchanged=reply["text"] == source["other"] and reply["stop"] == "eos",
                    edit=edit_cost(reply["text"], n))
    g = grade(source, reply)
    text = FAMILY(reply["text"]).replace("《", "").replace("》", "")
    false_absence = any(s in text for s in ("没有说文释文", "没有释文", "无释文", "没有释义", "未给出释文"))
    correct = g["joint"] if task == "duan_full" else (g["stages"] and g["abstains"] and not false_absence)
    return dict(head=source["head"], source=sha(source[task]), matched=bool(correct and g["eos"]),
                roles=g["formation"], stages=g["stages"], false_absence=false_absence)


def validate_reply(reply, tok, cap):
    ids, stop = reply["ids"], reply["stop"]
    check(stop in ("eos", "limit") and (len(ids) == cap if stop == "limit" else len(ids) < cap),
          "Invalid stop or answer length")
    check(all(0 <= t < 6400 and t != 2 for t in ids)
          and tok.decode(ids, skip_special_tokens=False) == reply["text"], "Invalid answer token stream")


def validate_general(general, old, weights):
    check(general["weights"] == weights and general["tokens"] == old["tokens"] == 16384,
          "Incorrect general weights or LM denominator")
    check(math.isfinite(general["language_nats"]), "Nonfinite LM loss")
    domains = {"crosswoz": 64, "oasst_en": 64, "oasst_zh": 13}
    check(general["tree_nats"].keys() == general["means"].keys() == domains.keys(), "Wrong dialogue domains")
    for name, n in domains.items():
        trees = general["tree_nats"][name]
        check(trees.keys() == old["tree_nats"][name].keys() and len(trees) == n, "Different dialogue trees")
        check(math.isclose(general["means"][name], float(np.mean(list(trees.values()))), abs_tol=1e-12),
              "Dialogue mean differs from the original tree scores")


def translation_scores(archive, panel):
    tok = codec()
    order = [(r["key"], r["corpus"], target) for r in panel for target in ("zh", "en")]
    records = read_lines(archive)
    check([(r["key"], r["corpus"], r["target"]) for r in records] == order, "Changed translation cases")
    for record in records:
        validate_reply(record, tok, 128)
    return scores(archive, panel)


def validate_parent():
    check(sha(REG) == REG_SHA, "Retention registration differs")
    reg = read(REG)
    for filename, pin in reg["bindings"].items():
        check(sha(filename) == pin, "Changed registered file: " + filename)
    w = reg["parent_weights"]
    select, fit, data = (read(BALANCED / f) for f in ("selection.json", "fit.json", "data.json"))
    check(select["qualified"] and select["weights"] == fit["weights"] == w
          and select["fit"] == sha(BALANCED / "fit.json") and select["data"] == sha(BALANCED / "data.json"),
          "Balanced decision differs")
    release = read(RUN / "balanced/terminal/release.json")
    check(all(release[k] == fit[k] for k in ("weights", "parent", "bilingual", "coefficient", "step"))
          and fit["coefficient"] == .5 and fit["protocol"] == data["protocol"] == sha(BALANCED / "protocol.md"),
          "Midpoint ancestry differs")
    source = read(PUBLIC / "sources.json")
    check(digest(memoryview(np.load(TEXT / "dev_tokens.npy", mmap_mode="r"))) == source["dev_sha"],
          "General LM token array differs")
    for name in ("dev.u16", "dev.json"):
        check(sha(RUN / "dialogue" / name) == read(PUBLIC / "dialogue-data.json")["files"][name],
              "Held dialogue input differs: " + name)
    g = read(BALANCED / "general.json")
    validate_general(g, g, w)
    check(select["general"] == {k: g[k] for k in ("means", "language_nats")}, "Parent general result differs")
    panel_path = RUN / "balanced/held.json"
    panel = read(panel_path)
    check(sha(panel_path) == data["panel"] and Counter(r["corpus"] for r in panel) == {"opus": 64, "flores": 64}
          and len({r["key"] for r in panel}) == 128
          and [{k: r[k] for k in ("key", "rank", "index", "corpus")} for r in panel] == data["ids"],
          "Fresh128 source roster differs")
    archive = BALANCED / "midpoint-translations.jsonl.gz"
    inference = select["inference"]["midpoint"]
    check(inference["weights"] == w and inference["rows"] == 256 and inference["answers"] == sha(archive),
          "Parent translation closure differs")
    parent_scores, parent_per = translation_scores(archive, panel)
    check(parent_scores == select["translation"]["midpoint"], "Parent translation recount differs")
    vis = read(BALANCED / "transfer.json")
    reserve = read(PUBLIC / "transfer-reservation.json")
    check(vis["weights"] == w and select["visual"] == sha(BALANCED / "transfer.json")
          and vis["roster"] == reserve["roster"] == sha(RUN / "transfer.json"), "Parent visual closure differs")
    pictured = read(RUN / "transfer.json")
    tok = codec()
    prior_visual = [r for r in vis["answers"] if r["task"] in ("unseen_font", *VIEWS)]
    for (task, entry, _, _, cap), answer in zip(visual_requests(pictured), prior_visual, strict=True):
        validate_reply(answer, tok, cap)
        check(task == answer["task"] and all(answer[k] == v for k, v in visual_grade(task, entry, answer).items()),
              "Original pictured source or grade differs")
    for task, n in (("unseen_font", 32), ("duan_full", 16), ("duan_partial", 16)):
        rows = [r for r in prior_visual if r["task"] == task]
        check(len(rows) == vis["totals"][task]["n"] == n
              and sum(r["matched"] for r in rows) == vis["totals"][task]["exact"], "Visual recount differs")
    return reg, panel, pictured, g, prior_visual, parent_scores, parent_per


def archive_ink(archive, ink, known):
    buf = io.BytesIO()
    ink.save(buf, format="PNG")
    data = buf.getvalue()
    key = digest(data)
    if key not in known:
        archive.writestr(key + ".png", data)
        known.add(key)
    return key


def fields(reply):
    return {k: reply[k] for k in ("text", "ids", "stop")}


def visual_outputs(model, tok, panel, prior, zip_out, known):
    modes, comparisons, rows = {}, {}, []
    for (task, entry, prompt_text, image, cap), previous in zip(visual_requests(panel), prior, strict=True):
        turns = [("user", prompt_text)]
        if task not in modes:
            full, ink = model.reply(tok, turns, image, cap)
            fast, cached_ink = generate_cached(model, tok, turns, image, cap)
            same = fields(full) == fields(fast)
            pixels = np.array_equal(np.asarray(ink), np.asarray(cached_ink))
            modes[task] = "cached" if same and pixels else "original"
            comparisons[task] = dict(ordinal=len(rows), full=fields(full), cached=fields(fast),
                                     full_ink=archive_ink(zip_out, ink, known),
                                     cached_ink=archive_ink(zip_out, cached_ink, known),
                                     same_reply=same, same_pixels=pixels, subsequent_decoder=modes[task])
            reply = full
            decoder = "original"
        else:
            decoder = modes[task]
            if decoder == "cached":
                reply, ink = generate_cached(model, tok, turns, image, cap)
            else:
                reply, ink = model.reply(tok, turns, image, cap)
        validate_reply(reply, tok, cap)
        grade_record = visual_grade(task, entry, reply)
        rows.append(dict(task=task, decoder=decoder, **grade_record, **fields(reply),
                         parent_matched=previous["matched"], ink=archive_ink(zip_out, ink, known)))
    return dict(answers=rows, parity=comparisons)


def translations(model, tok, panel, archive, zip_out, known):
    with archive.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as stream:
        for row in panel:
            for src, dst in (("en", "zh"), ("zh", "en")):
                reply, ink = generate_cached(model, tok, [("user", prompt(row[src], dst))], None, 128)
                record = dict(key=row["key"], corpus=row["corpus"], target=dst, **fields(reply),
                              ink=archive_ink(zip_out, ink, known))
                stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode())


def compare(before, after, tolerance, denominator, higher_is_better):
    loss = before - after if higher_is_better else after - before
    passed = after >= before - tolerance if higher_is_better else after <= before + tolerance
    return dict(parent=before, candidate=after, loss=loss, limit=tolerance, n=denominator, passed=passed)


def evaluate(pin, data, resource_dir, resources):
    reg, panel, pictured, old_g, old_v, old_t, old_per = data
    directory = Path(reg["candidate_folder"])
    check(re.fullmatch(r"[0-9a-f]{64}", pin), "The parent must supply the full terminal weight SHA256")
    r = read(directory / "release.json")
    check(r["weights"] == pin == sha(directory / "model.safetensors"), "External candidate weight SHA differs")
    check(r["parent"] == reg["parent_weights"], "Candidate predecessor differs")
    candidate_release = sha(directory / "release.json")
    result = OUT / "result.json"
    if result.exists():
        last = read(result)
        check(last["candidate"] == pin and last["registration"] == REG_SHA
              and last["release_sha256"] == candidate_release, "A different result is already sealed")
        for name, value in last["files"].items():
            check(sha(OUT / name) == value, "Sealed output differs: " + name)
        return
    start, cpu_start = time.monotonic(), time.process_time()
    bounds = reg["gates"]
    metrics = {}
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".running-") as tmp:
        stage = Path(tmp)
        general = general_retention(directory)
        validate_general(general, old_g, pin)
        write(stage / "general.json", general)
        for name, limit in bounds["maximum_rise_nats"].items():
            if name == "general_lm":
                metrics[name] = compare(old_g["language_nats"], general["language_nats"], limit, general["tokens"], False)
            else:
                metrics[name] = compare(old_g["means"][name], general["means"][name], limit,
                                        len(general["tree_nats"][name]), False)
        general_s = time.monotonic() - start
        model, tok, actual = restore(directory)
        check(actual == r and all(p.device.type == "cpu" for p in model.parameters()), "Candidate restore differs")
        known = set()
        with ZipFile(stage / "ink.zip", "w") as zip_out:
            begin = time.monotonic()
            visual = visual_outputs(model, tok, pictured, old_v, zip_out, known)
            visual_s = time.monotonic() - begin
            write(stage / "visual.json", visual)
            begin = time.monotonic()
            archive = stage / "translations.jsonl.gz"
            translations(model, tok, panel, archive, zip_out, known)
            translation_s = time.monotonic() - begin
        for task, limit in bounds["maximum_loss_exact_count"].items():
            rows = [x for x in visual["answers"] if x["task"] == task]
            c = compare(sum(x["parent_matched"] for x in rows), sum(x["matched"] for x in rows),
                        limit, len(rows), True)
            c.update(gains=sum(x["matched"] and not x["parent_matched"] for x in rows),
                     losses=sum(not x["matched"] and x["parent_matched"] for x in rows),
                     eos=sum(x["stop"] == "eos" for x in rows))
            metrics[task] = c
        new_t, new_per = translation_scores(archive, panel)
        for tag, limit in bounds["maximum_loss_mean_sentence_chrf2"].items():
            metrics[tag] = compare(old_t[tag]["chrf"], new_t[tag]["chrf"], limit, new_t[tag]["n"], True)
        write(stage / "translation-scores.json", dict(parent=old_t, candidate=new_t,
              by_sentence={tag: [dict(key=row["key"], parent=a, candidate=b)
                                 for row, a, b in zip((r for r in panel if r["corpus"] == tag.split("/")[0]),
                                                      old_per[tag], new_per[tag], strict=True)]
                           for tag in new_t}))
        with ZipFile(stage / "ink.zip") as archive_ink_file:
            refs = {x["ink"] for x in visual["answers"] + read_lines(archive)}
            for row in visual["parity"].values():
                refs.update((row["full_ink"], row["cached_ink"]))
            check(refs == known and all(digest(archive_ink_file.read(k + ".png")) == k for k in refs),
                  "Returned ink archive differs")
        files = {p.name: sha(p) for p in sorted(stage.iterdir())}
        resources.update(process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                         memory_peak=int((resource_dir / "memory.peak").read_text()),
                         swap_peak=int((resource_dir / "memory.swap.peak").read_text()),
                         cpu_seconds=time.process_time() - cpu_start, elapsed_seconds=time.monotonic() - start,
                         general_seconds=general_s, visual_seconds=visual_s, translation_seconds=translation_s,
                         torch_threads=torch.get_num_threads(), torch_version=str(torch.__version__))
        check(len(metrics) == 11 and resources["swap_peak"] == 0, "Incomplete retention or resource closure")
        check(sha(directory / "release.json") == candidate_release and sha(directory / "model.safetensors") == pin,
              "Candidate changed during retention")
        info = dict(passed=all(r["passed"] for r in metrics.values()), metrics=metrics,
                    registration=REG_SHA, evaluator=sha(__file__), parent=reg["parent_weights"],
                    candidate=pin, release_sha256=candidate_release, step=r["step"], files=files,
                    font_sha256=sha(ImageFont.truetype("DejaVuSerif.ttf", 45).path),
                    restore_sha256=sha("radial/native_chat.py"), resources=resources)
        write(stage / "result.json", info)
        for name in files:
            (stage / name).replace(OUT / name)
        (stage / "result.json").replace(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-parent", action="store_true")
    action.add_argument("--candidate-sha")
    args = parser.parse_args()
    resource_dir, resources = limits()
    resources["invocation"] = os.environ.get("INVOCATION_ID")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with REG.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = validate_parent()
        if args.check_parent:
            print("Verified the balanced checkpoint, held arrays, parent scores, 256 translation and 64 visual outputs.")
            return
        evaluate(args.candidate_sha, data, resource_dir, resources)
        result = read(OUT / "result.json")
        print(json.dumps({"passed": result["passed"], "metrics": result["metrics"], "sha256": sha(OUT / "result.json")}))


if __name__ == "__main__":
    main()
