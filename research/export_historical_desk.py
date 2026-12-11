"""Export an attributed study shelf separately from the browser's neural weights."""
from base64 import b64encode
from collections import defaultdict
import gzip
import json
from pathlib import Path
import pyarrow.parquet as pq
from radial.historical_glyph import STAGES, font, modern
from research.historical_glyph_data import PUBLIC, source, rank
from research.vision_paths import ilm_root
from research.chat_assets import checksum

OUT = Path("docs/glyphs")
def short(text,n=360):
    s=text.split("\n")[0].strip()
    return s if len(s)<=n else s[:n]+"…"


def main():
    grouped=defaultdict(dict)
    seen={}
    for r in json.loads((PUBLIC/"rows.json").read_bytes()):
        seen[r["head"]]=r["fit"]
    # Each record has one source-addressed example per attested category.
    for i,stage in enumerate(STAGES):
        for batch in pq.ParquetFile(source(stage)).iter_batches(batch_size=2048):
            for r in batch.to_pylist():
                c=r["char"]
                if len(c)!=1 or ord(c) not in font()[1] or not any(r["bits"]):
                    continue
                key=rank(r["glyph_id"])
                prev=grouped[c].get(i)
                if prev is None or key<prev[0]:
                    grouped[c][i]=(key,r["glyph_id"],b64encode(r["bits"]).decode())
    shelf={}
    for c,forms in grouped.items():
        shelf[c]=dict(forms={i:[gid,bits] for i,(_,gid,bits) in forms.items()},
                      fit=seen.get(c),ink=b64encode(modern(c).tobytes()).decode())
    base=ilm_root()/"datasets/ilm_etym/zh"
    editions={}
    for name in ("unihan","shuowen","wiktionary_glyph_origin"):
        path=base/(name+".jsonl.gz")
        editions[name]=checksum(path)
        with gzip.open(path,"rt") as f:
            for line in f:
                r=json.loads(line);c=r["char"]
                if c not in shelf:
                    continue
                if name=="unihan":
                    shelf[c]["definition"]=r.get("definition_en","")
                elif name=="shuowen":
                    shelf[c].setdefault("shuowen",[]).append([r["id"],r["volume"],r["text"]])
                elif r.get("texts"):
                    shelf[c]["origin"]=short(r["texts"][0])
    directory=OUT/"sources"
    directory.mkdir(exist_ok=True)
    shards=defaultdict(dict)
    for c,d in sorted(shelf.items()):
        shards[ord(c)%128][c]=d
    for n,entries in shards.items():
        (directory/(str(n)+".json")).write_text(json.dumps(entries,ensure_ascii=False,separators=(",",":")))
    (OUT/"release.json").write_text(json.dumps(dict(model=checksum(OUT/"model.safetensors"),
        characters=len(shelf),editions=editions,stages=STAGES,selection=checksum(PUBLIC/"evaluation.json")),indent=2))
    print(len(shelf),flush=True)


if __name__=="__main__":
    main()
