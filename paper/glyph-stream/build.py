"""Render both manuscripts and verify the numerical tables and original image pixels."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import fitz
from PIL import Image

from measure import digest, generate, Inputs

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"evidence/stream-v1").is_dir() and (p/"radial").is_dir())
STYLE=ROOT/"paper/visual-language/neurips_2026.sty"


def rgba(image):
    return image.size, sha256(image.convert("RGBA").tobytes()).hexdigest()


def pdfimage(doc, n):
    pix=fitz.Pixmap(doc,n)
    assert pix.n in (1,3) and not pix.alpha
    image=Image.frombytes("L" if pix.n==1 else "RGB",(pix.width,pix.height),pix.samples)
    kind,ref=doc.xref_get_key(n,"SMask")
    if kind!="null":
        assert kind=="xref"
        mask=fitz.Pixmap(doc,int(ref.split()[0]))
        assert mask.n==1 and (mask.width,mask.height)==image.size
        image.putalpha(Image.frombytes("L",image.size,mask.samples))
    return rgba(image)


def stage(directory,inputs):
    evidence=generate(inputs,directory)
    names={}
    for name in [*HERE.glob("*.tex"),STYLE]:
        if name.stem not in evidence["tables"]:
            shutil.copyfile(name,directory/name.name)
    images=directory/"images"
    images.mkdir(exist_ok=True)
    for path in evidence["images"]:
        parent,filename=path.rsplit("/",1)
        if path.startswith("open-inscription/mixed/"):
            filename=path.split("mixed/",1)[1].replace("/","-")
        if parent.endswith(("river","solar")):
            filename=parent.split("/")[-1]+"-"+filename
        if path.startswith("visual-typesetting/examples/"):
            filename="letters-"+path.split("/")[2]+"-"+("question.png" if "/question/" in path else filename)
        if path.startswith("reader-access/examples/page/"):
            filename="desk-"+parent.split("/")[-1]+"-"+filename
        if path.startswith("visual-input/examples/"):
            filename=parent.split("/")[-1]+"-"+filename
        if path.startswith("visual-anchor/examples/"):
            filename="anchor-"+parent.split("/")[-1]+"-"+filename
        if path.startswith("absent-point/examples/"):
            filename="blank-"+path.split("/")[2]+"-"+filename
        if path.startswith("open-library/browser/"):
            filename="mountain-"+filename
        if path.startswith("ink-span/desk/"):
            filename="span-"+parent.split("/")[-1]+"-"+filename
        if path.startswith("point-and-read/examples/"):
            assert parent.endswith("/compact")
            filename="pt-"+path.split("/")[2]+"-"+filename
        assert filename not in names
        target=images/filename
        shutil.copyfile(inputs.pool/path,target)
        with Image.open(target) as im:names[filename]=rgba(im)
    evidence["code"]={f.name:digest(f) for f in [HERE/"measure.py",HERE/"build.py",
                    HERE/"sources.json",*sorted(HERE.glob("*.tex")),STYLE]
                    if f.stem not in evidence["tables"]}
    return names,evidence


def typeset(base,directory):
    env={**os.environ,"SOURCE_DATE_EPOCH":"1797292800","FORCE_SOURCE_DATE":"1","TZ":"UTC"}
    for _ in range(3):
        cmd=["pdflatex","-no-shell-escape","-interaction=nonstopmode","-halt-on-error",base+".tex"]
        p=subprocess.run(cmd,cwd=directory,capture_output=True,env=env)
        if p.returncode:
            raise RuntimeError(p.stdout[-1294:].decode(errors="replace"))
    log=(directory/(base+".log")).read_text(errors="replace")
    return [line for line in log.splitlines() if any(
        x in line for x in ("Overfull", "undefined", "LaTeX Warning", "multiply defined",
                            "destination with the same", "Rerun to get", "Warning: Token"))]


def inspect(pdf,names):
    pictures=Counter()
    report=[]
    urls=set()
    pages={}
    with fitz.open(pdf) as doc:
        for i,p in enumerate(doc,start=1):
            text=p.get_text()
            assert len(text.split())>3 and "??" not in text,(i,text[:200])
            links=p.get_links()
            for link in links:
                if link.get("uri"):
                    url=link["uri"]
                    assert url.startswith("https://"),url
                    urls.add(url)
                else:
                    assert 0<=link["page"]<len(doc),link
            found=[]
            for obj in p.get_image_info(xrefs=True):
                item=pdfimage(doc,obj["xref"])
                assert item in names.values(),(i,item)
                pictures[item]+=1
                found.append(item[1])
                box=fitz.Rect(obj["bbox"])
                assert p.rect.contains(box) and box.x0>=12 and box.y0>=12
            for line in p.get_text("blocks"):
                if line[6]!=0:continue
                assert p.rect.contains(fitz.Rect(line[:4])),(i,line)
            pages[i]=dict(words=len(text.split()),pictures=found,links=len(links))
            report.append(f"{i}  {len(text.split()):4}w  {len(found):2} images   "+text.strip()[:54].replace("\n"," "))
        assert pictures==Counter(names.values()),(Counter(names.values())-pictures,pictures-Counter(names.values()))
        assert len(urls)>=18
    print(pdf.stem,*report,sep="\n")
    return dict(sha256=digest(pdf),pages=pages,links=sorted(urls),
                original_images=sum(pictures.values()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview",type=Path)
    a=ap.parse_args()
    if not __debug__:
        raise ValueError("run with assertions enabled")
    with TemporaryDirectory() as private:
        build=(a.preview or Path(private)).resolve()
        build.mkdir(parents=True,exist_ok=True)
        if build==HERE:raise ValueError("use a separate preview directory")
        inputs=Inputs(ROOT,HERE/"sources.json")
        pictures,evidence=stage(build,inputs)
        checks={}
        for edition in ("nature","neurips"):
            warnings=typeset(edition,build)
            checks[edition]=inspect(build/(edition+".pdf"),pictures)
            if warnings:
                if not a.preview: raise RuntimeError(warnings)
                print("layout",warnings)
        evidence["editions"]=checks
        (build/"evidence.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
        if not a.preview:
            for name in ("nature.pdf","neurips.pdf","evidence.json"):
                shutil.copyfile(build/name,HERE/name)


if __name__=="__main__":
    main()
