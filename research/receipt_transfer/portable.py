"""Run from release files in a new directory with explicit package roots, offline."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from importlib import metadata, util
import json
import os
import resource
import signal
import socket
import subprocess
import sys

import ilm_client

from . import study as s, contract as l, browser as client
from .study import c

METHOD = "a179432eb0767bb45059f30d05a07f564fc3d895"
MODEL = "models/glyph-stream/"
ASSETS = [
    "bytes.json",
    "tiles/manifest.json",
    "tiles/palette.bin",
    "tiles/fonts-hanazono.LICENSE.txt",
    "tiles/fonts-noto-cjk.LICENSE.txt",
    "amount-reader/detector.safetensors",
    "detector-transfer/assign-outside.safetensors",
    "detector-transfer/pen-outside.safetensors",
]
MODULES = [
    "torch",
    "numpy",
    "cv2",
    "PIL",
    "safetensors",
    "regex",
    "tiktoken",
    "orjson",
    "lxml",
]
SUPPORT = [
    "torchgen",
    "tiktoken_ext",
    "typing_extensions",
    "packaging",
    "filelock",
    "networkx",
    "sympy",
    "mpmath",
    "fsspec",
    "markupsafe",
    "jinja2",
    "yaml",
    "requests",
    "urllib3",
    "certifi",
    "charset_normalizer",
    "idna",
]
FILES = (
    ["ilm_client.py", "requirements-stream.txt"]
    + [MODEL + k for k in ASSETS]
    + ["equisymbol/document_eye/room." + x for x in ("html", "css", "js")]
)
BOOT = """
import sys,runpy,os
sys.path[:0]=[os.getcwd(),os.path.abspath('site')]
sys.argv=sys.argv[1:]
log=set()
def archive(name,params):
    if name=='open' and isinstance(params[0],str):
        addr=os.path.abspath(params[0])
        if addr.startswith(os.getcwd()+os.sep):log.add(os.path.relpath(addr))
        elif '/ProjectsLFS/' in addr and not addr.startswith(os.environ['HOME']+os.sep):raise RuntimeError(addr)
sys.addaudithook(archive)
try:
    runpy.run_module('equisymbol.receipt',run_name='__main__')
finally:
    import json
    with open('../imports.json','w') as f:
        json.dump(dict(paths=sorted(log),roots=sorted({k.split('.')[0] for k in sys.modules})),f)
"""


def git(*args):
    return subprocess.check_output(["git", *args])


def create(path):
    work = path / "checkout"
    work.mkdir()
    allowed = {
        name
        for name in git("ls-tree", "-r", "--name-only", METHOD, "equisymbol", "radial")
        .decode()
        .splitlines()
        if name.endswith(".py")
    }
    allowed.update(FILES)
    inventory = {}
    records = (
        git("ls-tree", "-r", METHOD, "equisymbol", "radial", *FILES)
        .decode()
        .splitlines()
    )
    for line in records:
        typ, name = line.split("\t", 1)
        if name not in allowed:
            continue
        assert (
            typ.startswith("100")
            and not Path(name).is_symlink()
            and Path(name).is_file()
        ), name
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # Link the committed bytes. Never create an extra model checkpoint.
        os.link(name, target)
        inventory[name] = dict(
            sha256=c.sha(target), bytes=target.stat().st_size, object=typ.split()[-1]
        )
    assert set(inventory) == allowed
    ids = (
        subprocess.check_output(
            ["git", "hash-object", "--stdin-paths"],
            input=("\n".join(sorted(allowed)) + "\n").encode(),
        )
        .decode()
        .splitlines()
    )
    assert ids == [inventory[name]["object"] for name in sorted(allowed)]
    assert not (work / ".local").exists() and not (work / "research").exists()
    # -IS disables user configuration, .pth injection and site packages.
    # Link installed distributions, without copying their binary dependencies.
    site = work / "site"
    site.mkdir()
    modules = {}
    for key in MODULES + SUPPORT:
        spec = util.find_spec(key)
        if not spec:
            if key in MODULES:
                raise ImportError(key)
            continue
        link = (
            Path(spec.origin)
            if spec.origin
            else Path(next(iter(spec.submodule_search_locations))) / "__init__.py"
        )
        if spec.submodule_search_locations:
            link = link.parent
        (site / link.name).symlink_to(link.resolve(), target_is_directory=link.is_dir())
        for lib in (link.parent / (key + ".libs"),):
            if lib.is_dir() and not (site / lib.name).exists():
                (site / lib.name).symlink_to(lib)
        if key in MODULES:
            version = getattr(__import__(key), "__version__", None)
            modules[key] = str(version) if version else metadata.version(key)
        if key == "torch":
            for info in link.parent.glob("torch-*.dist-info"):
                (site / info.name).symlink_to(info)
    return work, inventory, modules


def setup(path):
    command = [sys.executable, "-I", "-S", "-B", "-c", BOOT, "receipt"]
    env = dict(
        HOME=str(path),
        PATH="/usr/bin:/bin",
        LANG="C.UTF-8",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return command, dict(cwd=path / "checkout", env=env, text=True)


def load_test(stage, argv, status=0):
    before = perf_counter()
    command, args = setup(stage)
    test = subprocess.run([*command, *argv], **args, capture_output=True, timeout=150)
    if test.returncode != status:
        raise AssertionError(test.stderr[-2200:] + test.stdout[-400:])
    return (
        test.stdout,
        perf_counter() - before,
        json.loads((stage / "imports.json").read_bytes()),
    )


def pretest():
    with TemporaryDirectory(dir=s.W.resolve()) as temp:
        work, inv, mod = create(Path(temp))
        msg, elapsed, m = load_test(work.parent, ["--check"])
        assert json.loads(msg)["weights"] == l.api.PAST
        print(elapsed, mod, sorted(set(m["roots"]) & set(MODULES + SUPPORT)))
        print([k for k in m["paths"] if k.startswith("models/")])


@contextmanager
def serve(path):
    import selectors

    command, args = setup(path)
    then = perf_counter()
    # Port is private to this measurement. No long-lived service.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 8269))
    log = path / "browser.log"
    with log.open("w") as err:
        p = subprocess.Popen(
            [*command, "--port", "8269"], **args, stdout=subprocess.PIPE, stderr=err
        )
        try:
            with selectors.DefaultSelector() as select:
                select.register(p.stdout, selectors.EVENT_READ)
                assert select.select(120)
            msg = p.stdout.readline()
            if "http://127.0.0.1:8269/" not in msg:
                raise RuntimeError(msg + log.read_text()[-1000:])
            yield ilm_client.Reader(), perf_counter() - then
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        assert (
            p.returncode == 0 and "Traceback" not in log.read_text()
        ), log.read_text()[-1000:]
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", 8269)) != 0


def browser(api, tmp):
    caps = api.capabilities()
    assert caps["about"]["only"] == "receipt" and caps["receipt"] and not caps["spread"]
    photo = c.check(client.EXAMPLE, client.JPEG).read_bytes()
    im = s.photo(photo)
    a = api.receipt(photo)
    proof = client.physical(a, im)
    places = [
        client.layout.Place(tuple(b), i, 1.0)
        for i, b in enumerate(a.record["site_boxes"])
        if b[0] < b[2] and b[1] < b[3]
    ]
    eqp = client.placed.pack(client.see(client.layout.Page.take(im, tuple(places))))
    b = api.receipt(eqp)
    assert client.physical(b, im) == proof and client.core(a.record) == client.core(
        b.record
    )
    assert a.record["sha256"] == b.record["sha256"]
    assert (
        b.record["source"]["kind"] == "placed" and a.record["source"]["kind"] == "image"
    )
    try:
        api.ask("How much?", document=photo, mode="extract")
    except ilm_client.ReadingError:
        pass
    else:
        raise AssertionError("Unsupported page service")
    pics = {}
    errors = []
    with client.sync_playwright() as pw:
        net = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for lang, width, height in (("en-US", 1380, 984), ("zh-CN", 398, 855)):
                tab = net.new_page(
                    viewport=dict(width=width, height=height),
                    locale=lang,
                    accept_downloads=True,
                )
                tab.on("pageerror", lambda x: errors.append(str(x)))
                tab.on(
                    "request",
                    lambda x: None
                    if x.url.startswith((client.ui.ROOT, "blob:", "data:"))
                    else errors.append("external"),
                )
                assert tab.goto(client.ui.ROOT).ok
                tab.locator("#send:enabled").wait_for()
                assert tab.locator("#action option").count() == 1
                assert tab.locator("#action").input_value() == "receipt"
                assert tab.locator('[data-word="desk"]').is_hidden()
                for _ in range(2):
                    tab.locator("#locale").click()
                assert tab.locator("#words").is_hidden()
                tab.locator("#page").set_input_files(client.EXAMPLE)
                with tab.expect_response(
                    lambda res: res.url == client.ui.ROOT + "read", timeout=90000
                ) as data:
                    tab.locator("#send").click()
                answer = ilm_client._checked(data.value.json())
                assert answer.record["sha256"] == a.record["sha256"]
                tab.locator("article .money-row").last.wait_for()
                assert tab.locator("article .money-row").count() == 5
                assert (
                    tab.locator(".money-row .amount").nth(2).inner_text()
                    == a.record["values"]["total"]
                )
                tab.locator("article").evaluate("e=>e.scrollIntoView({block:'start'})")
                snap = tmp / (lang + ".png")
                client.ui.capture(tab, snap)
                tab.locator(".money-row .proof").first.click()
                tab.locator("#viewer:visible").wait_for()
                tab.locator("#close").click()
                with tab.expect_download() as dl:
                    tab.locator('article a[download="answer.eqg"]').click()
                assert dl.value.path().read_bytes() == a.glyphs
                pics[lang] = c.sha(snap)
                tab.close()
        finally:
            net.close()
    assert not errors, errors
    return a, b, proof, eqp, pics


def main():
    t, h = s.begin(
        "portable",
        s.R / "portable.py",
        s.R / "browser.py",
        "research/reading_conversation/browser.py",
        *l.bindings(),
    )
    with TemporaryDirectory(dir=s.W.resolve()) as temp:
        home = Path(temp)
        checkout, inventory, mods = create(home)
        msg, load, seen = load_test(home, ["--check"])
        assert json.loads(msg)["weights"] == l.api.PAST
        with serve(home) as (api, cold):
            a, b, proof, packed, pictures = browser(api, home)
        service = json.loads((home / "imports.json").read_bytes())
        print("photo", a.record["values"], proof, flush=True)
        (home / "source.jpg").write_bytes(client.EXAMPLE.read_bytes())
        (home / "source.eqp").write_bytes(packed)
        (home / "bad.jpeg").write_bytes(b"uncertain")
        out = home / "batch"
        msg, delay, fresh = load_test(
            home,
            ["--out", str(out), "../source.jpg", "../bad.jpeg", "../source.eqp"],
            1,
        )
        lines = [
            json.loads(line) for line in (out / "review.jsonl").read_text().splitlines()
        ]
        assert [line["state"] for line in lines] == ["review", "rejected", "review"]
        assert sorted(x.name for x in out.iterdir()) == [
            "000001",
            "000003",
            "review.jsonl",
        ]
        for r, item, source in [
            (a, lines[0], client.JPEG),
            (b, lines[2], c.digest(packed)),
        ]:
            folder = out / item["folder"]
            row = c.read(folder / "record.json", item["record_sha256"])
            assert (
                item["sha256"] == source
                and row["values"] == item["values"] == r.record["values"]
            )
            assert (
                client.core(row) == client.core(r.record)
                and row["sha256"] == r.record["sha256"]
            )
            assert all((folder / k).read_bytes() == blob for k, blob in r.files.items())
        paths = set()
        for imported in (seen, service, fresh):
            assert not set(imported["roots"]) & {"transformers", "research", "openai"}
            paths.update(imported["paths"])
        keys = sorted(k for k in paths if k in inventory)
        assert set(MODEL + a for a in ASSETS if not a.endswith(".txt")) <= set(keys)
        opened = {k: inventory[k] for k in keys}
        assert all(c.sha(checkout / k) == v["sha256"] for k, v in inventory.items())
        for tag, digest in pictures.items():
            snap = home / (tag + ".png")
            dst = s.A / "portable" / snap.name
            if dst.exists():
                c.check(dst, digest)
            else:
                c.install(dst, lambda f: f.write(snap.read_bytes()))
        disk = sum(
            r["bytes"] for name, r in inventory.items() if name.startswith(MODEL)
        )
        s.finish(
            "portable",
            t,
            h,
            split=l.SPLIT,
            code=METHOD,
            protocol="Only committed package files and the listed assets in the isolated working tree. -I -S -B, installed modules via symlinks. No independent OS installation.",
            staged=dict(
                count=len(inventory),
                bytes=sum(r["bytes"] for r in inventory.values()),
                asset_bytes=disk,
                files=FILES,
            ),
            imports=mods,
            observed=opened,
            used=sorted(set(service["roots"]) & set(MODULES + SUPPORT)),
            rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            seconds=dict(check=load, server=cold, batch=delay, request=a.seconds),
            example=dict(
                photograph=client.JPEG,
                packet=c.digest(packed),
                proof=proof,
                values=a.record["values"],
                evidence=a.record["sha256"],
            ),
            screenshots=pictures,
            one_only=True,
            verified=True,
            batch=["image", "rejected", "placed"],
        )


if __name__ == "__main__":
    main()
