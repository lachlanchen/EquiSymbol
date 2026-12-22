"""Reproduce the open question reader with only the files in forms-files.txt."""

import os
import orjson
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from . import study as s
from .study import c

MANIFEST = Path("forms-files.txt")
OUTPUT = s.A / "package.json"

# Run outside the repository. An installed editable local package must not silently
# repair an omitted file. No research code, answer tables or model hub are required.
PROBE = r"""
from pathlib import Path
from hashlib import sha256
import sys,json
import cv2,torch
from equisymbol import ask_form as ask, quote_visually as quote
from radial.stream_folio import png
from radial.ilm.tokens import vocabulary
from equisymbol.visual_dialogue import reading

def check(query,folder):
    x=reading.take(query)
    folder.mkdir()
    p=folder/'ask'
    p.write_bytes(x.assets()['glyphs.eqg'])
    t=folder/'tokens.json'
    t.write_text(json.dumps(dict(vocabulary='native',ids=vocabulary().encode(query))))
    q=folder/'image.png'
    q.write_bytes(png(x.picture()))
    routes=dict(text=query,glyphs=p,tokens=t,image=q,layout=folder/'image'/'input')
    rows={}
    for kind, value in routes.items():
        inp=quote.input_stream(kind,value)
        receipt=net.read(inp)
        receipt.write(folder/kind)
        r=json.loads((folder/kind/'result.json').read_bytes())
        for name,d in r['files'].items():
            assert sha256((folder/kind/name).read_bytes()).hexdigest()==d
        assert reading.folder(folder/kind/'input').picture().tobytes()==x.picture().tobytes()
        rows[kind]={k:r[k] for k in ('title','status','opening','ink','box','options','request','page','choices')}
        rows[kind]['outputs']={k:v for k,v in r['files'].items() if k.startswith('answer.')}
    assert all(z==rows['text'] for z in rows.values())
    use=quote.ask(net.network,net.edition,x)
    u=use.record
    assert (u['request'],u['opening'],u['scores'])==(r['request'],receipt.record['opening'],receipt.record['choices'])
    if r['ink'] is not None:
        assert u['ink']==r['ink'] and all(u['files'][k]==v for k,v in rows['text']['outputs'].items())
    return dict(routes=list(routes),fields=rows['text'])

torch.set_num_threads(1)
cv2.setNumThreads(1)
net=ask.Reader.load()
tests=json.loads(sys.stdin.read())
out={tag:check(text,Path(tag)) for tag,text in tests.items()}
modules=[]
root=Path.cwd()
for name,m in list(sys.modules.items()):
    k=name.split('.')[0]
    if k in ('equisymbol','radial','research') and getattr(m,'__file__',None):
        modules.append(str(Path(m.__file__).resolve().relative_to(root)))
assert not {'transformers','tokenizers'}.intersection(sys.modules)
# Image routes use torchvision.ops.nms in scan_vision.decode.
assert 'torchvision.ops' in sys.modules
from importlib.metadata import version
versions={k:version(k).split('+')[0] for k in ('torch','torchvision')}
for k,v in versions.items():
    assert k+'=='+v in Path('requirements-forms.txt').read_text().splitlines()
print(json.dumps(dict(tests=out,modules=sorted(set(modules)),runtime=versions)))
"""


def run(service):
    start = c.start()
    info, b = s.read("service", service)
    files = MANIFEST.read_text().splitlines()
    assert files == sorted(set(files))
    paths = [Path(k[1:]) for k in files]
    assert all(
        k.startswith("/")
        and not p.is_absolute()
        and ".." not in p.parts
        and p.is_file()
        for k, p in zip(files, paths)
    )
    assert all(
        str(p).startswith(
            (
                "docs/",
                "equisymbol/",
                "radial/",
                "models/",
                "forms-files",
                "requirements-forms",
            )
        )
        for p in paths
    )
    package = c.pins(paths)
    sizes = {str(p): p.stat().st_size for p in paths}
    selected = {y["tag"]: y["index"] for y in info["cli"]}
    assert set(selected) == {
        lang + "-" + kind for lang in s.LANG for kind in ("returned", "declined")
    }
    bank = {y["index"]: y for y in info["specimens"]}
    text = {tag: bank[i]["query"] for tag, i in selected.items()}
    with TemporaryDirectory(dir=".local/stream-v1") as base:
        path = Path(base)
        for p in paths:
            (path / p.parent).mkdir(exist_ok=True, parents=True)
            os.link(p, path / p)
        p = subprocess.run(
            [sys.executable, "-B", "-c", PROBE],
            input=orjson.dumps(text),
            stdout=subprocess.PIPE,
            check=True,
            cwd=path,
            env=dict(
                os.environ,
                PYTHONPATH="",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                CUDA_VISIBLE_DEVICES="",
            ),
        )
        probe = orjson.loads(p.stdout)
    assert set(probe["modules"]) <= set(package)
    for tag, i in selected.items():
        f = s.A / "examples" / f"{i:05d}" / "strongest" / "result.json"
        target = c.read(f, info["assets"][str(f)])
        z = probe["tests"][tag]
        assert len(z["routes"]) == 5
        for k, v in z["fields"].items():
            if k == "outputs":
                assert v == {
                    k: v for k, v in target["files"].items() if k.startswith("answer.")
                }
            else:
                assert v == target[k]
    b |= package | c.pins([s.R / "package.py"])
    c.verify(b)
    receipt = dict(
        bindings=b,
        service=service,
        stage="package",
        cost=c.cost(start),
        selected=selected,
        bytes=sum(sizes.values()),
        sizes=sizes,
        source_modules=probe["modules"],
        runtime=probe["runtime"],
        tests=probe["tests"],
    )
    print(
        "package", c.save(OUTPUT, receipt), len(paths), sum(sizes.values()), flush=True
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
