"""Queue a local training round from new supervised examples, book pages or plain text."""

import argparse
import io
import json
from pathlib import Path

from PIL import Image, ImageOps
from research.vision_data import WORK, atom, digest, rank, write_manifest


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
            yield prompt, answer, (path.parent / r["image"]).read_bytes() if r.get("image") else None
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
                    yield "Transcribe the text in this image.", answer, pixels.tobytes("png")
    elif path.suffix.lower() in (".md", ".txt"):
        text=path.read_text().strip()
        for i in range(0,len(text),768):
            passage=text[i:i+768]
            cut=len(passage)//2
            if cut >= 24:
                yield "Continue this passage.\n"+passage[:cut], passage[cut:], None
    else:
        raise ValueError(f"Unsupported source extension {path.suffix}")


def register(paths):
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
        def key(prompt):
            return digest(" ".join(prompt.casefold().split()).encode())
        def identity(prompt,image):
            return key(prompt),image
        held_text=set()
        held_images=set()
        for held in [WORK/"validation.jsonl",WORK/"test.jsonl",*sorted((WORK/"intake").glob("*.held.jsonl"))]:
            for raw in held.read_text().splitlines():
                r=json.loads(raw)
                if r.get("image"):
                    held_images.add(raster_id((registry/r["image"]).read_bytes()))
                else:
                    held_text.add(key(r["prompt"]))
        seen=set()
        for manifest in [WORK/"train.jsonl",*queue.glob("*.jsonl")]:
            for line in manifest.read_text().splitlines():
                r=json.loads(line)
                seen.add(identity(r["prompt"],r.get("image")))
        rows=[]
        for path in paths:
            for prompt,answer,data in consume(path):
                source=digest(data) if data else None
                k=identity(prompt,source)
                if key(prompt) in held_text or k in seen or (data and raster_id(data) in held_images):
                    continue
                seen.add(k)
                if data and not (registry/source).exists():
                    image_file=registry/source
                    temp=image_file.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(image_file)
                rows.append(dict(task="new_material",prompt=prompt,answer=answer,image=source,
                                 group=digest(json.dumps(k).encode()),source=sources[str(path)]))
        if not rows:
            raise ValueError("No new matched training examples")
        rows.sort(key=lambda r:rank(r["group"]))
        if len(rows) < 2:
            raise ValueError("Provide at least two distinct examples to reserve a new-material check")
        # Group on source pixels when an image occurs with multiple questions.
        families = sorted({r.get("image") or r["group"] for r in rows},key=rank)
        if len(families) < 2:
            raise ValueError("A new batch needs at least two independent input groups")
        hold = set(families[:min(24,max(1,len(families)//10))])
        held = [r for r in rows if (r.get("image") or r["group"]) in hold]
        train = [r for r in rows if (r.get("image") or r["group"]) not in hold]
        held_path = WORK/"intake"/(number+".held.jsonl")
        write_manifest(held_path,held)
        write_manifest(dest,train)
        atom(WORK/"intake"/(number+".json"),dict(sources=sources,examples=len(rows),manifest=digest(dest.read_bytes())))
        return dest

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("materials",type=Path,nargs="+")
    print(register(parser.parse_args().materials))
