"""Measure complete fresh reader commands from either import tree on the same one-core host."""

from collections import defaultdict
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from radial.ilm.tokens import vocabulary, partner_bytes
from radial.stream_ink_sheet import unpack
from research import check_ilm_interface as check
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

ROOT = check.HERE
HERE = ROOT / "portable"
PLAN = "45b73b2b36278e577efe370e0691e0e5c523cb1db0bcade91a10e61cb06e28a9"
BASE = "e726cbe13b87541a04fd8611f01914b1f72314171feba3e6f3adc8fbc0497fe9"
EDITION = {
    "earlier": "2489fca5e5522928a9fa2f783ef4ad27120afc99",
    "portable": "822bb51c13b570adf79ac7b6e8d8c2a24ad542e8",
}
SWAP = ("radial/ilm/__main__.py", "radial/ilm/language.py", "radial/stream_scroll_input.py")
MORE = ("radial/ilm/tokens.py", "radial/ilm/records.py")
NEW = "portable"
WRAP = """
import json,resource,sys
import radial,radial.ilm
root=sys.argv[1]
radial.__path__.insert(0,root+"/radial")
radial.ilm.__path__.insert(0,root+"/radial/ilm")
if sys.argv[2]=="block":
    class BlockTorch:
        def find_spec(self,fullname,path,target=None):
            if fullname.partition(".")[0]=="torch":
                raise RuntimeError("Disallowed import: "+fullname)
    sys.meta_path.insert(0,BlockTorch())
sys.argv=sys.argv[2:]
import radial.ilm.__main__ as cli
report=cli.run(cli.parser().parse_args())
for k in ("radial.ilm.__main__","radial.ilm.language","radial.stream_scroll_input"):
    if not sys.modules[k].__file__.startswith(root+"/"):
        raise RuntimeError("Wrong release "+k)
with open("/proc/self/status") as f:
    high=int(next(line.split()[1] for line in f if line.startswith("VmHWM:")))
print(json.dumps(dict(answer=report,rss=high,usage=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch="torch" in sys.modules)))
"""


def module(commit, key):
    return subprocess.check_output(["git", "show", commit + ":" + key])


def overlay(loc, release):
    info = {}
    for f in SWAP:
        data = module(EDITION[release], f)
        target = loc / release / f
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
        info[f] = sha(target)
        if release == NEW:
            assert sha(f) == info[f]
    return info


def requests(folder):
    counter = 0
    for lang, (q, p, a, b) in check.CASES.items():
        for style, src in (
            ("intact", p),
            ("swapped", p.replace(a, "\ufffd").replace(b, a).replace("\ufffd", b)),
        ):
            key = lang + "-" + style
            source = check.BEFORE / key / "bare"
            for mode in ("stream", "frame", ("tokens", "qwen", "bytes", "file")[counter]):
                work = folder / key / mode
                work.mkdir(parents=True)
                args = []
                for field, text in (("question", q), ("source", src)):
                    f = work / field
                    path = source / (field + ".html")
                    if mode == "stream":
                        f = path
                    elif mode == "frame":
                        f.write_bytes(unpack(path.read_bytes()).framed())
                    elif mode == "file":
                        f.write_bytes(text.encode())
                    elif mode == "bytes":
                        write(f, [b64encode(bytes([i])).decode() for i in text.encode()])
                    elif mode == "qwen":
                        write(f, partner_bytes().encode(text))
                    else:
                        write(f, vocabulary().encode(text))
                    args.extend(["--" + field + "-" + mode, str(f)])
                yield key, mode, [*args, "--press", "trained", "--qwen-output"], work
            counter += 1


def invoke(tmp, release, mode, args, out):
    cmd = [sys.executable, "-c", WRAP, str(tmp / release), mode, "read", *args, "--output", str(out)]
    t = perf_counter()
    job = subprocess.run(cmd, capture_output=True, timeout=120)
    dt = perf_counter() - t
    if job.returncode:
        raise RuntimeError(job.stderr.decode())
    raw = json.loads(job.stdout)
    report = raw["answer"]
    assert read(out / "answer.json") == report
    for file, bind in report["files"].items():
        assert sha(out / file) == bind
    report.pop("seconds")
    return report, dict(
        seconds=dt, rss_kib=raw["rss"], fork_inclusive_kib=raw["usage"], torch=raw["torch"]
    )


def summarize(samples):
    tables = {}
    for release in EDITION:
        cases = defaultdict(list)
        for s in samples:
            if s["edition"] == release:
                cases[s["id"], s["mode"]].append(s)
        assert len(cases) == 12 and all(len(v) == 3 for v in cases.values())
        facts = {}
        for field in ("seconds", "rss_kib"):
            per = {
                key + "/" + group: median(t[field] for t in times)
                for (key, group), times in cases.items()
            }
            facts[field] = dict(
                median=median(per.values()),
                maximum=max(t[field] for v in cases.values() for t in v),
                records=per,
            )
        tables[release] = facts
    return tables, all(
        tables[NEW][k]["median"] < tables["earlier"][k]["median"] for k in ("seconds", "rss_kib")
    )


def replicate(tmp, original):
    folder = tmp / "repeat"
    folder.mkdir()
    (folder / "protocol.md").symlink_to((ROOT / "protocol.md").resolve())
    base = check.HERE
    check.HERE = folder
    try:
        check.main(original["plan"], original["prediction"])
    finally:
        check.HERE = base
    updated = read(folder / "check.json")
    assert updated["summary"] == original["summary"]
    for older, now in zip(original["cases"], updated["cases"], strict=True):
        for version in (older, now):
            for mode in ("read", "writer"):
                for k in ("wall", "load"):
                    version[mode].pop(k)
        assert older == now
    return read(folder / "check.json")


def main(pin):
    start = perf_counter()
    cgroup = cpu()
    final = HERE / "result.json"
    if (
        not __debug__
        or pin != BASE
        or sha(ROOT / "check.json") != pin
        or sha(HERE / "protocol.md") != PLAN
        or final.exists()
    ):
        raise ValueError("Use the original signed comparison")
    before = read(ROOT / "check.json")
    records = {r["key"]: r for r in before["cases"]}
    for path, expected in before["code"].items():
        assert (
            sha(path) if path not in SWAP else sha256(module(EDITION["earlier"], path)).hexdigest()
        ) == expected
    for f in MORE:
        assert Path(f).read_bytes() == module(EDITION[NEW], f)
    codes = {k: sha(k) for k in (*before["code"], *MORE, "research/bench_ilm_portable.py")}
    samples = []
    blocked = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        code = {r: overlay(folder, r) for r in EDITION}
        cases = list(requests(folder))
        for index, (key, mode, args, work) in enumerate(cases):
            truth = records[key]
            initial = None
            for j in range(3):
                sequence = list(EDITION)
                if (index + j) % 2:
                    sequence.reverse()
                for rank, w in enumerate(sequence):
                    report, sample = invoke(folder, w, "timed", args, work / f"job-{j}-{rank}")
                    if initial is None:
                        initial = report
                    assert report == initial and report["files"] == truth["read"]["files"]
                    assert (report["input"]["question"], report["input"]["source"]) == (
                        truth["question"]["pictures"],
                        truth["source"]["pictures"],
                    )
                    assert sample["torch"] == (w == "earlier")
                    samples.append(dict(id=key, mode=mode, edition=w, rep=j, order=rank, **sample))
            control, cost = invoke(folder, NEW, "block", args, work / "block")
            assert not cost["torch"] and control == initial
            blocked.append(
                dict(
                    id=key,
                    mode=mode,
                    answer=sha256(json.dumps(control, sort_keys=True).encode()).hexdigest(),
                    files=control["files"],
                )
            )
            print(key, mode, "checked", len(samples), flush=True)
        summary, success = summarize(samples)
        again = replicate(folder, before)
    total = receipt(cgroup, start)
    assert total["seconds"] < 2700 and not total["swap_bytes"]
    assert codes == {k: sha(k) for k in codes}
    write(HERE / "interface.json", again)
    write(
        final,
        dict(
            plan=PLAN,
            baseline=pin,
            commits=EDITION,
            changed=code,
            code=codes,
            interface=sha(HERE / "interface.json"),
            observations=samples,
            block_verified=blocked,
            summary=summary,
            faster_lighter=success,
            cost=total,
        ),
    )
    print(sha(final), success, total)


if __name__ == "__main__":
    main(*sys.argv[1:])
