"""Queue a local training round from new supervised examples, book pages or plain text."""

import argparse
import io
import json
from pathlib import Path

from PIL import Image, ImageOps
from research.vision_data import WORK, atom, digest, rank, write_manifest


BOOK_RESERVATION = Path("evidence/multimodal/reference-books/intake-exclusions.json")


def normalized_key(text):
    return digest(" ".join(text.casefold().split()).encode())


def raster_id(data):
    with Image.open(io.BytesIO(data)) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        return digest(str(im.size).encode()+b"\0"+im.tobytes())


def consume(path):
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prompt, answer = r["prompt"].strip(), r["answer"].strip()
            if not prompt or not answer:
                raise ValueError("Each supervised row needs a nonempty prompt and answer")
            yield prompt, answer, (path.parent / r["image"]).read_bytes() if r.get("image") else None, r.get("group")
    elif path.suffix.lower() == ".pdf":
        import fitz
        with fitz.open(path) as book:
            for page in book:
                for block in page.get_text("blocks",sort=True):
                    if block[6]!=0:
                        continue
                    answer=block[4].strip()
                    if not 3 <= len(answer) <= 1000:
                        continue
                    box=fitz.Rect(block[:4]) & page.rect
                    if box.is_empty:
                        continue
                    pixels=page.get_pixmap(matrix=fitz.Matrix(1.6,1.6),clip=box,alpha=False)
                    yield "Transcribe the text in this image.", answer, pixels.tobytes("png"), str(page.number)
    elif path.suffix.lower() in (".md", ".txt"):
        text=path.read_text().strip()
        for i in range(0,len(text),768):
            passage=text[i:i+768]
            cut=len(passage)//2
            if cut >= 24:
                yield "Continue this passage.\n"+passage[:cut], passage[cut:], None, str(i//(768*4))
    else:
        raise ValueError(f"Unsupported source extension {path.suffix}")


def register(paths, weight_storage="bf16"):
    import fcntl
    queue=WORK/"queue"
    queue.mkdir(parents=True,exist_ok=True)
    with (queue/".intake.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sources = {str(p):digest(p.read_bytes()) for p in paths}
        number = digest(json.dumps(sorted(sources.values())).encode())
        dest=queue/(number+".jsonl")
        if dest.exists():
            return dest
        registry=WORK/"images"
        registry.mkdir(exist_ok=True)
        key = normalized_key
        edition = json.loads(BOOK_RESERVATION.read_text()) if BOOK_RESERVATION.exists() else {}
        reserved_questions = set(edition.get("questions", []))
        reserved_answers = set(edition.get("answers", []))
        pixels={}
        def raster(source):
            if source and source not in pixels:
                pixels[source]=raster_id((registry/source).read_bytes())
            return pixels.get(source)
        # Older JSONL deliveries namespaced family IDs by file hash. Recover their
        # stable declared family aliases when the original local source is available.
        aliases={}
        for receipt_path in (WORK/"intake").glob("*.json"):
            for filename,source_hash in json.loads(receipt_path.read_text()).get("sources",{}).items():
                file=Path(filename)
                if file.suffix.lower()==".jsonl" and file.is_file() and digest(file.read_bytes())==source_hash:
                    for line in file.read_text().splitlines():
                        if line.strip():
                            name=json.loads(line).get("group")
                            if name is not None:
                                old=digest((source_hash+"/"+str(name)).encode())
                                aliases[old]=digest(("declared-family/"+str(name)).encode())
        protected,trained,seen=set(),set(),set()
        def signatures(prompt,shape,group):
            return {("group",aliases.get(group,group)),
                    ("image",shape) if shape else ("text",key(prompt))}
        protected.update(("group", value) for value in edition.get("families", []))
        for held in [WORK/"validation.jsonl",WORK/"test.jsonl",*(WORK/"intake").glob("*.held.jsonl")]:
            for raw in held.read_text().splitlines():
                r=json.loads(raw)
                protected.update(signatures(r["prompt"],raster(r.get("image")),r["group"]))
        for manifest in [WORK/"train.jsonl",*queue.glob("*.jsonl")]:
            for line in manifest.read_text().splitlines():
                r=json.loads(line)
                shape=raster(r.get("image"))
                trained.update(signatures(r["prompt"],shape,r["group"]))
                seen.add((key(r["prompt"]),shape))
        rows=[]
        # Merge all families linked by identical decoded rasters or typed questions.
        parents={}
        def representative(item):
            while parents.setdefault(item,item)!=item:
                parents[item]=parents[parents[item]]
                item=parents[item]
            return item
        for path in paths:
            for prompt,answer,data,family in consume(path):
                source=digest(data) if data else None
                if source and source not in pixels:
                    pixels[source]=raster_id(data)
                shape=pixels.get(source)
                input_key=("image",shape) if shape else ("text",key(prompt))
                if family is None:
                    group=source or key(prompt)
                elif path.suffix.lower()==".jsonl":
                    group=digest(("declared-family/"+str(family)).encode())
                else:
                    group=digest((sources[str(path)]+"/"+str(family)).encode())
                gkey=("group",group)
                left,right=representative(input_key),representative(gkey)
                if left!=right:
                    parents[max(left,right)]=min(left,right)
                if key(prompt) in reserved_questions or key(answer) in reserved_answers:
                    protected.add(gkey)
                # Even duplicate rows establish group links for split exclusion.
                exact=(key(prompt),shape)
                if exact in seen:
                    continue
                seen.add(exact)
                if data and not (registry/source).exists():
                    image_file=registry/source
                    temp=image_file.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(image_file)
                rows.append(dict(task="new_material",prompt=prompt,answer=answer,image=source,
                                 group=group,source=sources[str(path)]))
        blocked={representative(item) for item in protected if item in parents}
        train_only={representative(item) for item in trained if item in parents}
        rows=[r for r in rows if representative(("group",r["group"])) not in blocked]
        rows.sort(key=lambda r:rank(r["group"]))
        if not rows:
            raise ValueError("No new matched training examples")
        groups={representative(("group",r["group"])) for r in rows}
        eligible=sorted(groups-train_only,key=lambda g:rank(json.dumps(g)))
        count=min(24,max(1,len(groups)//10))
        hold=set(eligible[:min(count,len(groups)-1)])
        if not hold:
            raise ValueError("A new batch needs an independent, previously unseen validation group")
        held=[r for r in rows if representative(("group",r["group"])) in hold]
        train=[r for r in rows if representative(("group",r["group"])) not in hold]
        held_path = WORK/"intake"/(number+".held.jsonl")
        write_manifest(held_path,held)
        # The running trainer can discover the manifest as soon as it is renamed.
        pending = dest.with_suffix(".pending")
        written = write_manifest(pending, train)
        atom(WORK/"intake"/(number+".json"),dict(sources=sources,examples=len(rows),manifest=written["sha256"],
                                                weight_storage=weight_storage))
        pending.replace(dest)
        return dest

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("materials",type=Path,nargs="+")
    parser.add_argument("--weight-storage", choices=("bf16", "deterministic-bf16", "deterministic-packed"), default="bf16")
    args = parser.parse_args()
    print(register(args.materials, args.weight_storage))
