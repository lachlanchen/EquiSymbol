"""Package each terminal model and export the selected public weights and examples."""
import gzip
import json
import shutil
import tarfile
from pathlib import Path

from research.chat_assets import checksum
from research.story.train import write
from research.tenfold.data import OUT,WORK
from research.tenfold.dialogue_data import HOME


def archive(folder,path):
    release=json.loads((folder/"release.json").read_text())
    names=sorted(["release.json",*release["files"]])
    for name,d in release["files"].items():
        if checksum(folder/name)!=d:raise ValueError(name)
    with path.open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as gz, tarfile.open(fileobj=gz,mode="w|") as tar:
        for name in names:
            f=folder/name
            info=tarfile.TarInfo(name);info.size=f.stat().st_size;info.mode=0o644
            with f.open("rb") as src:tar.addfile(info,src)
    return dict(archive=path.name,bytes=path.stat().st_size,sha256=checksum(path),parameters=release["parameters"],
                manifest=checksum(folder/"release.json"))


def copy_release(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    release=json.loads((folder/"release.json").read_text())
    for file in ["release.json",*release["files"]]:
        shutil.copyfile(folder/file,dest/file)
        assert checksum(folder/file)==checksum(dest/file)


def story_release():
    result=json.loads((OUT/"result.json").read_text())
    measured=json.loads((OUT/"measurements.json").read_text())
    w=result["selected"]; selected=WORK/w; public=Path("docs/micro/model")
    copy_release(selected,public)
    keys={"micro":w,"reference":"reference","minimind":"minimind"}
    samples=[dict(prompt=r["prompt"],answers={k:measured["arms"][arm]["samples"][i]["text"] for k,arm in keys.items()})
             for i,r in enumerate(measured["arms"][w]["samples"])]
    write(public.parent/"comparison.json",dict(source="evidence/tenfold",test_sha256=result["measurements"],
          samples=samples,parameters=measured["arms"][w]["parameters"],n_stories=result["n_stories"],n_wiki=result["n_wiki"],
          scores={sp:{k:result["models"][a][sp]["bits_per_byte"] for k,a in keys.items()} for sp in ("stories","wiki")}))
    return w


def main():
    w=story_release()
    dfit=json.loads(Path("evidence/tenfold-dialogue/fit.json").read_text())
    assert json.loads((HOME/"final/release.json").read_text())==dfit["final"]
    copy_release(HOME/"final",Path("models/minimind-factored"))
    out=WORK/"packages";out.mkdir(exist_ok=True)
    selection=json.loads((OUT/"selection.json").read_text())
    packages={}
    for name in selection["checkpoints"]:
        slug="equisymbol-micro" if name==w else "equisymbol-micro-"+name
        packages[name]=archive(WORK/name,out/(slug+".tar.gz"))
    for name in ("initial","final"):
        packages["minimind-"+name]=archive(HOME/name,out/f"minimind-factored-{name}.tar.gz")
    write(OUT/"downloads.json",dict(selected=w,packages=packages))


if __name__=="__main__":
    main()
