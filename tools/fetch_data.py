"""Download the public study inputs, reusing and verifying local copies."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

INPUTS = {
    "Python-3.12.8.tar.xz":("https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tar.xz","c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e"),
    "go1.23.4.src.tar.gz":("https://go.dev/dl/go1.23.4.src.tar.gz","ad345ac421e90814293a9699cca19dd5238251c3f687980bbcae28495b263531"),
}
WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
for split,sha in (("train","e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),("validation","204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),("test","5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91")):
    name=split+"-00000-of-00001.parquet"
    INPUTS["wiki/"+name]=(WIKI+name,sha)


def fetch(folder):
    for name,(url,digest) in INPUTS.items():
        path=folder/name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Existing file fails digest check: {name}")
            print("verified",name)
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        h=hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
            tmp=Path(out.name)
        try:
            with urlopen(url,timeout=60) as source, tmp.open("wb") as out:
                while block:=source.read(1024*1024):
                    h.update(block)
                    out.write(block)
            if h.hexdigest()!=digest:raise ValueError(f"Unexpected release bytes: {name}")
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
        print("downloaded",name)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="?",default=Path(".local"))
    fetch(parser.parse_args().folder)
