"""Run the short checkout against a whole paper, then open the six supplied pages."""

import fcntl
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import reading, ink, print_run
from research.reading_edition.install import measure
from research.sightline import checkout
from research.visual_dialogue import common as c
from research.vision_paths import gpu_lock
from . import study as s, delivery as d

BOOK = Path(
    "../ImagizedLanguageModel/publication/ilm-nature/versions/2026-12-26-4b8cc75e/reading.pdf"
)
DOC = "609e04dab5d9623362a7c0734b44913a99df825d6cf5079eeb3a7818cef1bafa"
TASKS = [
    {
        "label": "spelling",
        "q": "In the table about checking the same 96 regions, what is the joint count for the extra spelling check?",
        "page": 11,
    },
    {
        "label": "drawings",
        "q": "With predicted spelling, how many of the 64 historical pages had both sets of drawings in the right order?",
        "page": 50,
    },
    {
        "label": "radical",
        "q": "从篆字照片预测部首再生成释义时，两位评阅者各自认可了几个完整的意思？",
        "page": 112,
    },
    {
        "label": "egypt",
        "q": "How many words did the Egyptian lemma disambiguation reader see in training?",
        "page": 118,
    },
    {
        "label": "names",
        "q": "Which two dictionary headwords illustrate the mistakes in sentence editing about word origins?",
        "page": 129,
    },
    {
        "label": "usage",
        "q": "图示的中文用例到英文释义实验，在训练数据里有多少个词头对应多个图示词义？",
        "page": 169,
    },
]


def install(tree):
    assert d.LIST.read_bytes() == d.listing()
    paths = checkout.list_files(d.LIST.read_text())

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    head = git("rev-parse", "HEAD")
    names = list(map(str, paths))
    snapshot = {
        path: line.split()[2]
        for line, path in (
            r.split("\t", 1)
            for r in git("ls-tree", "-r", head, "--", *names).splitlines()
        )
    }
    assert len(names) == len(snapshot)
    assert [snapshot[name] for name in names] == git(
        "hash-object", "--", *names
    ).splitlines()
    for name in paths:
        assert name.is_file() and not name.is_symlink()
        dest = tree / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(name, dest)
    return dict(
        commit=head, count=len(paths), bytes=sum(p.stat().st_size for p in paths)
    )


def verify(folder):
    keys = [r["page"] for r in TASKS]
    assert len(set(keys)) == 6
    out = []
    for i, r in enumerate(TASKS):
        item = dict(r)
        hit = key = None
        for mode in ("found", "given"):
            root = folder / mode / r["label"]
            info = c.read(root / "reply.json")
            assert info["path"] == "vision" and info["writer"] == "ink"
            for path, h in info["files"].items():
                c.check(root / path, h)
            actual = reading.opaque((root / "answer.eqg").read_bytes())
            from PIL import Image

            with Image.open(root / "answer.png") as img:
                assert print_run.recover(img, info["boxes"]) == actual
            item[mode] = dict(
                stop=info["stop"],
                complete=info["complete"],
                text=info["text"],
                packet=info["files"]["answer.eqg"],
                prompt=info["prompt_positions"],
                cells=len(actual),
            )
            if mode == "given":
                assert (
                    info["given"] == r["page"] and key == info["files"]["question.png"]
                )
                if hit["selected"] == r["page"]:
                    assert info["rgb"] == hit["entry"]["rgb"]
                    assert item["found"] == item["given"]
                continue
            hit = info["retrieval"]
            key = info["files"]["question.png"]
            assert hit["cached"] == (i != 0)
            assert hit["documents"] == len(hit["order"]) == len(hit["scores"]) == 174
            assert (
                ink.visual_hash(ink.photo((root / "search.png").read_bytes()))
                == ink.visual_hash(ink.photo((root / "question.png").read_bytes()))
                == hit["question"]["rgb"]
            )
            assert (
                ink.visual_hash(ink.photo((root / "source.png").read_bytes()))
                == hit["entry"]["rgb"]
            )
            assert hit["order"] == sorted(
                range(1, 175), key=lambda j: -hit["scores"][j - 1]
            )
            assert hit["selected"] == hit["order"][0]
            item.update(
                rank=hit["order"].index(r["page"]) + 1,
                short_rank=[j for j in hit["order"] if j in keys].index(r["page"]) + 1,
                selected=hit["selected"],
                tie=hit["tie"],
                index_s=hit["index_s"],
                search_s=hit["search_s"],
                matches=hit["matches"],
                order=hit["order"],
                scores=hit["scores"],
            )
            if not i:
                browser = c.read(folder / "browser.json")
                b = browser["captured"]
                for k in [
                    "order",
                    "scores",
                    "selected",
                    "matches",
                    "question",
                    "entry",
                ]:
                    assert hit[k] == b[k], k
                assert b["cached"] and browser["page"] == hit["entry"]["rgb"]
                assert (
                    browser["reply"]
                    == item["found"]["packet"]
                    == c.sha(folder / "browser.eqg")
                )
                assert (
                    browser["stop"] == info["stop"] and browser["text"] == info["text"]
                )
                assert browser["port_closed"]
        out.append(item)
    return dict(
        cases=out,
        browser=browser,
        short=sum(r["short_rank"] == 1 for r in out),
        full=sum(r["rank"] == 1 for r in out),
        index_bytes=(folder / "index/pages.bin").stat().st_size,
        index_header=(folder / "index/pages.json").stat().st_size,
        files={
            str(p.relative_to(folder)): c.sha(p)
            for p in folder.rglob("*")
            if p.is_file()
        },
    )


def main(pin):
    t = s.begin("pdf", True)
    pkg = s.read("delivery", pin)
    c.check(d.LIST, pkg["listing"])
    c.check(BOOK, DOC)
    c.check(d.PROTOCOL, d.PROTOCOL_SHA)
    assert all(
        " | " + str(r["page"]) + " |"
        in d.PROTOCOL.read_text().split(r["q"])[1].splitlines()[0]
        for r in TASKS
    )
    bound = s.bind(
        s.path("delivery"),
        s.R / "check_browser.py",
        s.R / "delivery.py",
        s.R / "use_book.py",
        d.PROTOCOL,
        "research/reading_edition/install.py",
        "research/sightline/checkout.py",
        "research/vision_paths.py",
        "research/follow_ink/machine.py",
    )
    steps = {}
    target = s.W / "book"
    if target.exists():
        raise FileExistsError(target)
    os.umask(0o077)
    with gpu_lock().open("a+") as lock, TemporaryDirectory(dir=s.W) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tree = Path(staging).resolve() / "short"
        folder = tree.parent / "book"
        folder.mkdir()
        pack = install(tree)
        assert not (tree / ".local").exists()
        try:
            with measure(steps, "setup"):
                assert (
                    checkout.run(tree, "equisymbol.setup_sightline")["result"][
                        "alphabet"
                    ]
                    == "linked"
                )
            for r in TASKS:
                with measure(steps, r["label"]):
                    checkout.run(
                        tree,
                        "equisymbol.open_volume",
                        str(BOOK.resolve()),
                        "--index",
                        str(folder / "index"),
                        "--ask",
                        r["q"],
                        "--arm",
                        "ink",
                        "--limit",
                        "192",
                        "--out",
                        str(folder / "found" / r["label"]),
                    )
            c.save(folder / "requests.json", TASKS)
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            for k in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
                env.pop(k, None)
            os.link(s.R / "check_browser.py", tree / "visitor.py")
            with measure(steps, "browser_and_given"):
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "visitor.py",
                        str(BOOK.resolve()),
                        str(folder),
                    ],
                    env=env,
                    cwd=tree,
                    check=True,
                    timeout=1800,
                )
            final = verify(folder)
            c.check(BOOK, DOC)
            c.verify(pkg["bindings"])
        except BaseException:
            folder.rename(s.W / ("interrupted-" + os.environ["INVOCATION_ID"]))
            raise
        folder.rename(target)
    s.publish(
        "pdf",
        t,
        bound,
        delivery=pin,
        article=DOC,
        installation=pack,
        intervals=steps,
        **final,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
